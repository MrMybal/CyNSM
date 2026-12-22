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

// Same as footprint() in pyramid.cpp: texels under texel i of the next level, with the part each takes.
void footprint(uint i, uint size, out uint first, out float weight[3]) {
    first = 2u * i;
    weight = {0.5, 0.5, 0.0};
    if (size == 1u) {
        first = 0u;
        weight = {1.0, 0.0, 0.0};
    } else if ((size & 1u) != 0u) {
        uint c = size / 2u;
        float inv = 1.0 / float(size);
        weight = {float(c - i) * inv, float(c) * inv, float(i + 1u) * inv};
    }
}

float4 reduceOdd(uint3 tid) {
    uint firstX, firstY;
    float wx[3], wy[3];
    footprint(tid.x, pc.srcW, firstX, wx);
    footprint(tid.y, pc.srcH, firstY, wy);
    float zMin = 1.0;
    float zMax = 0.0;
    float2 means = float2(0.0, 0.0);
    [ForceUnroll]
    for (uint j = 0u; j < 3u; ++j) {
        [ForceUnroll]
        for (uint i = 0u; i < 3u; ++i) {
            float w = wx[i] * wy[j];
            if (w <= 0.0) continue;
            float4 t = gSrcMip.Load(int4(int(firstX + i), int(firstY + j), int(tid.z), 0));
            zMin = min(zMin, t.x);
            means += w * t.yz;
            zMax = max(zMax, t.w);
        }
    }
    return float4(zMin, clamp(means.x, zMin, zMax), clamp(means.y, zMin * zMin, zMax * zMax), zMax);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dstW || tid.y >= pc.dstH || tid.z >= pc.cascadeCount) {
        return;
    }
    if ((pc.srcW > 1u && (pc.srcW & 1u) != 0u) || (pc.srcH > 1u && (pc.srcH & 1u) != 0u)) {
        gDstMip[tid] = reduceOdd(tid);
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
