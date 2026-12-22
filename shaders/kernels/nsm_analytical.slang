// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Analytical fallback pass: Hard SM / PCF 16-tap / Analytical PCSS (16+16 taps).

import cynsm;

[[vk::binding(0, 0)]] StructuredBuffer<CynsmLightDesc> gLight;
[[vk::binding(1, 0)]] Texture2D<float4> gWorldPosDepth;
[[vk::binding(2, 0)]] Texture2D<float4> gWorldNormal;
[[vk::binding(3, 0)]] Texture2DArray<float4> gPyramid;
[[vk::binding(4, 0)]] [vk::image_format("r32f")] RWTexture2D<float> gShadowOut;

struct PushConstants {
    uint width;
    uint height;
    uint smBaseW;
    uint smBaseH;
    uint backendMode;
    uint pad0;
};
[[vk::push_constant]] PushConstants pc;

float evalCascade(CynsmShadowProjection p, float ndotl, uint px, uint py) {
    if (pc.backendMode == CYNSM_BACKEND_HARD_SM) {
        return cynsmEvalHardSm(p, gPyramid, pc.smBaseW, pc.smBaseH, ndotl);
    }
    if (pc.backendMode == CYNSM_BACKEND_PCF16) {
        return cynsmEvalPcf16(p, gPyramid, pc.smBaseW, pc.smBaseH, ndotl, px, py, 2.0);
    }
    return cynsmEvalAnalyticalPcss(p, gPyramid, pc.smBaseW, pc.smBaseH, ndotl, px, py);
}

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
    if (ndotl <= 0.0 || !cynsmInsideSpotCone(light, worldPos)) {
        gShadowOut[tid.xy] = 0.0;
        return;
    }

    CynsmCascadeLookup cascades = cynsmProjectToCascades(light, linDepth, worldPos);
    float v = evalCascade(cascades.primary, ndotl, tid.x, tid.y);
    if (cascades.blendFactor > 0.0) {
        v = lerp(v, evalCascade(cascades.secondary, ndotl, tid.x, tid.y), cascades.blendFactor);
    }
    gShadowOut[tid.xy] = clamp(v, 0.0, 1.0);
}
