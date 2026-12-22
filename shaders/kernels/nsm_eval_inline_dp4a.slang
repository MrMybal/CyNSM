// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Single-pass fused CyNSM evaluation using CyNNL 0.4.0 INT8 DP4a inline evaluator.

import cynnl;
import cynsm;

[[vk::binding(0, 0)]] StructuredBuffer<CynsmLightDesc> gLight;
[[vk::binding(1, 0)]] StructuredBuffer<CynsmFeatureNorm> gNorm;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(5, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(7, 0)]] ByteAddressBuffer gInt8Weights;
[[vk::binding(8, 0)]] StructuredBuffer<float> gInt8Scales;
[[vk::binding(9, 0)]] StructuredBuffer<float> gMlpFp32;
[[vk::binding(10, 0)]] Texture2D<float4> gWorldPosDepth;
[[vk::binding(11, 0)]] Texture2D<float4> gWorldNormal;
[[vk::binding(12, 0)]] Texture2DArray<float4> gPyramid;
[[vk::binding(13, 0)]] [vk::image_format("r32f")] RWTexture2D<float> gShadowOut;

struct PushConstants {
    uint width;
    uint height;
    uint smBaseW;
    uint smBaseH;
    uint outputMode;
    uint networkId;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    float4 posDepth = gWorldPosDepth.Load(int3(int(tid.x), int(tid.y), 0));
    float linDepth = posDepth.w;
    if (!(linDepth > 0.0 && isfinite(linDepth))) {
        gShadowOut[tid.xy] = 1.0;
        return;
    }

    CynsmLightDesc light = gLight[0];
    float3 worldPos = posDepth.xyz;
    float3 worldNormal = cynsmSafeNormalize(gWorldNormal.Load(int3(int(tid.x), int(tid.y), 0)).xyz);
    float3 toLight = cynsmDirectionToLight(light, worldPos);
    float ndotl = dot(worldNormal, toLight);
    if (ndotl <= 0.0) {
        gShadowOut[tid.xy] = 0.0;
        return;
    }

    CynsmCascadeSelection sel = cynsmSelectCascade(light, linDepth);
    CynsmShadowProjection p0 = cynsmProjectToCascade(light, sel.primaryIndex, worldPos);
    if (!p0.inside) {
        gShadowOut[tid.xy] = 1.0;
        return;
    }

    float feat[32];
    cynsmExtractFeatures(p0, gPyramid, pc.smBaseW, pc.smBaseH, ndotl, linDepth * cynsmMetersPerUnit(light), feat);

    if (sel.blendFactor > 1e-4 && sel.secondaryIndex != sel.primaryIndex) {
        CynsmShadowProjection p1 = cynsmProjectToCascade(light, sel.secondaryIndex, worldPos);
        if (p1.inside) {
            float feat1[32];
            cynsmExtractFeatures(p1, gPyramid, pc.smBaseW, pc.smBaseH, ndotl, linDepth * cynsmMetersPerUnit(light), feat1);
            float b = sel.blendFactor;
            [ForceUnroll]
            for (uint k = 0u; k < 32u; ++k) {
                feat[k] = lerp(feat[k], feat1[k], b);
            }
        }
    }

    float adaptiveVis = feat[30];
    cynsmApplyNormalization(feat, gNorm[0]);

    float inVec[CYNNL_MAX_HIDDEN];
    [ForceUnroll]
    for (uint i = 0u; i < 32u; ++i) {
        inVec[i] = feat[i];
    }
    [ForceUnroll]
    for (uint i = 32u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = 0.0;
    }

    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineDp4a(gEvalDesc[0], pc.networkId, gEncSlices, gGridLevels, gEncParamsFp16,
                        gMlpLayers, gInt8Weights, gInt8Scales, gMlpFp32, inVec, outVec);

    float vis = (pc.outputMode == CYNSM_OUTPUT_HYBRID_FILTER)
        ? cynsmCombineHybrid(outVec[0], outVec[1], outVec[2], adaptiveVis)
        : clamp(outVec[0], 0.0, 1.0);
    gShadowOut[tid.xy] = isfinite(vis) ? vis : 1.0;
}
