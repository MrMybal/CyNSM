// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Finalizes flat batch VkNetwork::recordInfer output into the R32F shadow visibility image.

import cynsm;

[[vk::binding(0, 0)]] StructuredBuffer<float> gNetOut;
[[vk::binding(1, 0)]] StructuredBuffer<float2> gAuxIn;
[[vk::binding(2, 0)]] [vk::image_format("r32f")] RWTexture2D<float> gShadowOut;

struct PushConstants {
    uint width;
    uint height;
    uint outputMode;
    uint pad0;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    uint idx = tid.y * pc.width + tid.x;
    float2 aux = gAuxIn[idx];
    if (aux.x < -0.5) {
        gShadowOut[tid.xy] = 0.0;
        return;
    }
    if (aux.x < 0.5) {
        gShadowOut[tid.xy] = 1.0;
        return;
    }
    float vis = 1.0;
    if (pc.outputMode == CYNSM_OUTPUT_HYBRID_FILTER) {
        vis = cynsmCombineHybrid(gNetOut[idx * 3u + 0u], gNetOut[idx * 3u + 1u],
                                 gNetOut[idx * 3u + 2u], aux.y);
    } else {
        vis = clamp(gNetOut[idx], 0.0, 1.0);
    }
    gShadowOut[tid.xy] = isfinite(vis) ? vis : 1.0;
}
