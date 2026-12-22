// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Lightweight motion-vector temporal reprojection + depth/normal disocclusion rejection + 3x3 clamp.

import cynsm;

[[vk::binding(0, 0)]] Texture2D<float> gCurrShadow;
[[vk::binding(1, 0)]] Texture2D<float> gPrevShadow;
[[vk::binding(2, 0)]] Texture2D<float4> gCurrPosDepth;
[[vk::binding(3, 0)]] Texture2D<float4> gPrevPosDepth;
[[vk::binding(4, 0)]] Texture2D<float4> gCurrNormal;
[[vk::binding(5, 0)]] Texture2D<float4> gPrevNormal;
[[vk::binding(6, 0)]] Texture2D<float2> gMotionVectors;
[[vk::binding(7, 0)]] [vk::image_format("r32f")] RWTexture2D<float> gOutShadow;

struct PushConstants {
    uint width;
    uint height;
    float historyWeight;
    float depthRejectRel;
    float normalRejectDot;
    float neighborhoodClamp;
    uint enabled;
    float minDepth; // 0.1 m, in the host's units
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    int2 px = int2(int(tid.x), int(tid.y));
    float currV = gCurrShadow.Load(int3(px, 0));
    float currD = gCurrPosDepth.Load(int3(px, 0)).w;
    if (pc.enabled == 0u || !(currD > 0.0 && isfinite(currD))) {
        gOutShadow[tid.xy] = currV;
        return;
    }

    float2 mv = gMotionVectors.Load(int3(px, 0));
    float prevU = (float(tid.x) + 0.5) / float(pc.width) + mv.x;
    float prevV = (float(tid.y) + 0.5) / float(pc.height) + mv.y;
    if (prevU < 0.0 || prevU >= 1.0 || prevV < 0.0 || prevV >= 1.0) {
        gOutShadow[tid.xy] = currV;
        return;
    }

    int maxX = int(pc.width) - 1;
    int maxY = int(pc.height) - 1;
    int nx = clamp(int(floor(prevU * float(pc.width))), 0, maxX);
    int ny = clamp(int(floor(prevV * float(pc.height))), 0, maxY);

    float prevD = gPrevPosDepth.Load(int3(nx, ny, 0)).w;
    float3 currN = cynsmSafeNormalize(gCurrNormal.Load(int3(px, 0)).xyz);
    float3 prevN = cynsmSafeNormalize(gPrevNormal.Load(int3(nx, ny, 0)).xyz);
    float relDepthDiff = abs(currD - prevD) / max(currD, pc.minDepth);
    if (!(prevD > 0.0) || relDepthDiff > pc.depthRejectRel || dot(currN, prevN) < pc.normalRejectDot) {
        gOutShadow[tid.xy] = currV;
        return;
    }

    float fx = prevU * float(pc.width) - 0.5;
    float fy = prevV * float(pc.height) - 0.5;
    int x0 = clamp(int(floor(fx)), 0, maxX);
    int y0 = clamp(int(floor(fy)), 0, maxY);
    int x1 = min(x0 + 1, maxX);
    int y1 = min(y0 + 1, maxY);
    float tx = clamp(fx - float(x0), 0.0, 1.0);
    float ty = clamp(fy - float(y0), 0.0, 1.0);

    float h00 = gPrevShadow.Load(int3(x0, y0, 0));
    float h10 = gPrevShadow.Load(int3(x1, y0, 0));
    float h01 = gPrevShadow.Load(int3(x0, y1, 0));
    float h11 = gPrevShadow.Load(int3(x1, y1, 0));
    float histV = lerp(lerp(h00, h10, tx), lerp(h01, h11, tx), ty);

    float nMin = currV;
    float nMax = currV;
    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int cy = clamp(px.y + dy, 0, maxY);
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = clamp(px.x + dx, 0, maxX);
            float nv = gCurrShadow.Load(int3(cx, cy, 0));
            nMin = min(nMin, nv);
            nMax = max(nMax, nv);
        }
    }
    float clampedHist = clamp(histV, max(0.0, nMin - pc.neighborhoodClamp), min(1.0, nMax + pc.neighborhoodClamp));
    float alpha = clamp(pc.historyWeight, 0.0, 0.98);
    gOutShadow[tid.xy] = lerp(currV, clampedHist, alpha);
}
