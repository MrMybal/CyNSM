// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// GPU Shadow Loss + Exact Analytical Output Gradient kernel for CyNNL 0.4.0 Split Forward / Backward.
// Computes weighted BCE + Charbonnier L1 + gather-form Spatial Gradient Loss (zero atomics for gradients).

import cynnl;
import cynsm;

[[vk::binding(0, 0)]] StructuredBuffer<float> gPred;
[[vk::binding(1, 0)]] StructuredBuffer<float> gTarget;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gValidMask;
[[vk::binding(3, 0)]] StructuredBuffer<float> gAdaptiveVis;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gDLdOutput;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gLossAccum;

struct PushConstants {
    uint width;
    uint height;
    uint validCount;
    uint outputMode;
    float bceWeight;
    float charbWeight;
    float spatialGradWeight;
    float penumbraBoost;
    float contactEdgeBoost;
    float bceEps;
    float charbEps;
    float spatialGradEps;
};
[[vk::push_constant]] PushConstants pc;

float charbVal(float d, float eps) {
    return sqrt(d * d + eps * eps) - eps;
}

float charbGrad(float d, float eps) {
    return d / sqrt(d * d + eps * eps);
}

float resolveVis(uint idx) {
    if (pc.outputMode == CYNSM_OUTPUT_HYBRID_FILTER) {
        float vDir = gPred[idx * 3u + 0u];
        float wPen = gPred[idx * 3u + 1u];
        float cCon = gPred[idx * 3u + 2u];
        float aVis = gAdaptiveVis[idx];
        float blended = vDir * (1.0 - 0.5 * wPen) + aVis * (0.5 * wPen);
        float contactScale = 0.5 + 0.5 * cCon;
        return blended * contactScale;
    }
    return gPred[idx];
}

groupshared float sWorkgroupLoss[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gIndex : SV_GroupIndex) {
    float localLoss = 0.0;
    if (tid.x < pc.width && tid.y < pc.height) {
        uint idx = tid.y * pc.width + tid.x;
        uint outDim = (pc.outputMode == CYNSM_OUTPUT_HYBRID_FILTER) ? 3u : 1u;

        if (pc.validCount == 0u || gValidMask[idx] == 0u) {
            for (uint o = 0u; o < outDim; ++o) {
                gDLdOutput[idx * outDim + o] = 0.0;
            }
        } else {
            float invN = 1.0 / float(pc.validCount);
            float v = resolveVis(idx);
            float t = clamp(gTarget[idx], 0.0, 1.0);

            float gtGradMag = 0.0;
            if (tid.x + 1u < pc.width && gValidMask[idx + 1u] != 0u) {
                gtGradMag += abs(clamp(gTarget[idx + 1u], 0.0, 1.0) - t);
            }
            if (tid.y + 1u < pc.height && gValidMask[idx + pc.width] != 0u) {
                gtGradMag += abs(clamp(gTarget[idx + pc.width], 0.0, 1.0) - t);
            }
            float pixW = 1.0 + pc.penumbraBoost * (4.0 * t * (1.0 - t)) + pc.contactEdgeBoost * min(gtGradMag, 1.0);

            float lossContrib = 0.0;
            float dV = 0.0;

            if (pc.bceWeight > 0.0) {
                float vc = clamp(v, pc.bceEps, 1.0 - pc.bceEps);
                float bce = -(t * log(vc) + (1.0 - t) * log(1.0 - vc));
                lossContrib += pc.bceWeight * pixW * bce;
                if (v > pc.bceEps && v < 1.0 - pc.bceEps) {
                    float dBce = (-t / vc) + ((1.0 - t) / (1.0 - vc));
                    dV += pc.bceWeight * pixW * dBce;
                }
            }

            if (pc.charbWeight > 0.0) {
                float diff = v - t;
                lossContrib += pc.charbWeight * pixW * charbVal(diff, pc.charbEps);
                dV += pc.charbWeight * pixW * charbGrad(diff, pc.charbEps);
            }

            if (pc.spatialGradWeight > 0.0) {
                if (tid.x + 1u < pc.width && gValidMask[idx + 1u] != 0u) {
                    float tR = clamp(gTarget[idx + 1u], 0.0, 1.0);
                    float dR = (resolveVis(idx + 1u) - v) - (tR - t);
                    lossContrib += pc.spatialGradWeight * charbVal(dR, pc.spatialGradEps);
                    dV -= pc.spatialGradWeight * charbGrad(dR, pc.spatialGradEps);
                }
                if (tid.x > 0u && gValidMask[idx - 1u] != 0u) {
                    float tL = clamp(gTarget[idx - 1u], 0.0, 1.0);
                    float dL = (v - resolveVis(idx - 1u)) - (t - tL);
                    dV += pc.spatialGradWeight * charbGrad(dL, pc.spatialGradEps);
                }
                if (tid.y + 1u < pc.height && gValidMask[idx + pc.width] != 0u) {
                    float tD = clamp(gTarget[idx + pc.width], 0.0, 1.0);
                    float dD = (resolveVis(idx + pc.width) - v) - (tD - t);
                    lossContrib += pc.spatialGradWeight * charbVal(dD, pc.spatialGradEps);
                    dV -= pc.spatialGradWeight * charbGrad(dD, pc.spatialGradEps);
                }
                if (tid.y > 0u && gValidMask[idx - pc.width] != 0u) {
                    float tU = clamp(gTarget[idx - pc.width], 0.0, 1.0);
                    float dU = (v - resolveVis(idx - pc.width)) - (t - tU);
                    dV += pc.spatialGradWeight * charbGrad(dU, pc.spatialGradEps);
                }
            }

            float gV = dV * invN;
            if (pc.outputMode == CYNSM_OUTPUT_HYBRID_FILTER) {
                float vDir = gPred[idx * 3u + 0u];
                float wPen = gPred[idx * 3u + 1u];
                float cCon = gPred[idx * 3u + 2u];
                float aVis = gAdaptiveVis[idx];
                float blended = vDir * (1.0 - 0.5 * wPen) + aVis * (0.5 * wPen);
                float contactScale = 0.5 + 0.5 * cCon;

                gDLdOutput[idx * 3u + 0u] = gV * contactScale * (1.0 - 0.5 * wPen);
                gDLdOutput[idx * 3u + 1u] = gV * contactScale * 0.5 * (aVis - vDir);
                gDLdOutput[idx * 3u + 2u] = gV * 0.5 * blended;
            } else {
                gDLdOutput[idx] = gV;
            }

            localLoss = lossContrib * invN;
        }
    }

    // Workgroup reduction avoids intra-wavefront CAS contention on AMD Wave64 lockstep SIMDs
    sWorkgroupLoss[gIndex] = localLoss;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (gIndex < stride) {
            sWorkgroupLoss[gIndex] += sWorkgroupLoss[gIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gIndex == 0u && sWorkgroupLoss[0] != 0.0) {
        cynnlAtomicAddFloat(gLossAccum, 0u, sWorkgroupLoss[0]);
    }
}
