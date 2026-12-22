// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Extracts 32-float features into a flat FP32 buffer for batch VkNetwork::recordInfer (e.g., GpuCoopMat).

import cynsm;

[[vk::binding(0, 0)]] StructuredBuffer<CynsmLightDesc> gLight;
[[vk::binding(1, 0)]] StructuredBuffer<CynsmFeatureNorm> gNorm;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gFeaturesOut;
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> gAuxOut; // x: 1=valid, 0=sky(vis=1), -1=backface(vis=0); y: adaptiveVis
[[vk::binding(4, 0)]] Texture2D<float4> gWorldPosDepth;
[[vk::binding(5, 0)]] Texture2D<float4> gWorldNormal;
[[vk::binding(6, 0)]] Texture2DArray<float4> gPyramid;

struct PushConstants {
    uint width;
    uint height;
    uint smBaseW;
    uint smBaseH;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    uint idx = tid.y * pc.width + tid.x;
    uint baseOff = idx * CYNSM_FEATURE_DIM;

    float4 posDepth = gWorldPosDepth.Load(int3(int(tid.x), int(tid.y), 0));
    float linDepth = posDepth.w;
    if (!(linDepth > 0.0 && isfinite(linDepth))) {
        gAuxOut[idx] = float2(0.0, 1.0);
        [ForceUnroll]
        for (uint k = 0u; k < 32u; ++k) gFeaturesOut[baseOff + k] = 0.0;
        return;
    }

    CynsmLightDesc light = gLight[0];
    float3 worldPos = posDepth.xyz;
    float3 worldNormal = cynsmSafeNormalize(gWorldNormal.Load(int3(int(tid.x), int(tid.y), 0)).xyz);
    float3 toLight = cynsmDirectionToLight(light, worldPos);
    float ndotl = dot(worldNormal, toLight);
    if (ndotl <= 0.0) {
        gAuxOut[idx] = float2(-1.0, 0.0);
        [ForceUnroll]
        for (uint k = 0u; k < 32u; ++k) gFeaturesOut[baseOff + k] = 0.0;
        return;
    }

    CynsmCascadeSelection sel = cynsmSelectCascade(light, linDepth);
    CynsmShadowProjection p0 = cynsmProjectToCascade(light, sel.primaryIndex, worldPos);
    if (!p0.inside) {
        gAuxOut[idx] = float2(0.0, 1.0);
        [ForceUnroll]
        for (uint k = 0u; k < 32u; ++k) gFeaturesOut[baseOff + k] = 0.0;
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
            for (uint k = 0u; k < 32u; ++k) feat[k] = lerp(feat[k], feat1[k], b);
        }
    }

    float adaptiveVis = feat[30];
    cynsmApplyNormalization(feat, gNorm[0]);

    gAuxOut[idx] = float2(1.0, adaptiveVis);
    [ForceUnroll]
    for (uint k = 0u; k < 32u; ++k) {
        gFeaturesOut[baseOff + k] = feat[k];
    }
}
