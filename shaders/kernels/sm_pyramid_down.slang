// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

import cynsm;

[[vk::binding(0, 0)]] Texture2DArray<float4> gSrcMip;
[[vk::binding(1, 0)]] [vk::image_format("rgba32f")] RWTexture2DArray<float4> gDstMip;

struct PushConstants {
    uint srcW;
    uint srcH;
    uint dstW;
    uint dstH;
    uint cascadeCount;
    uint pad0;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dstW || tid.y >= pc.dstH || tid.z >= pc.cascadeCount) {
        return;
    }
    int sx0 = int(min(tid.x * 2u, pc.srcW - 1u));
    int sx1 = int(min(tid.x * 2u + 1u, pc.srcW - 1u));
    int sy0 = int(min(tid.y * 2u, pc.srcH - 1u));
    int sy1 = int(min(tid.y * 2u + 1u, pc.srcH - 1u));
    int layer = int(tid.z);

    float4 t00 = gSrcMip.Load(int4(sx0, sy0, layer, 0));
    float4 t10 = gSrcMip.Load(int4(sx1, sy0, layer, 0));
    float4 t01 = gSrcMip.Load(int4(sx0, sy1, layer, 0));
    float4 t11 = gSrcMip.Load(int4(sx1, sy1, layer, 0));

    float zMin = min(min(t00.x, t10.x), min(t01.x, t11.x));
    float zMean = 0.25 * (t00.y + t10.y + t01.y + t11.y);
    float zMeanSq = 0.25 * (t00.z + t10.z + t01.z + t11.z);
    float zMax = max(max(t00.w, t10.w), max(t01.w, t11.w));

    gDstMip[uint3(tid.x, tid.y, tid.z)] = float4(zMin, zMean, zMeanSq, zMax);
}
