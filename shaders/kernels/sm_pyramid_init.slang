// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

import cynsm;

[[vk::binding(0, 0)]] Texture2DArray<float> gShadowMap;
[[vk::binding(1, 0)]] [vk::image_format("rgba32f")] RWTexture2DArray<float4> gPyramidL0;

struct PushConstants {
    uint width;
    uint height;
    uint cascadeCount;
    uint pad0;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height || tid.z >= pc.cascadeCount) {
        return;
    }
    float z = gShadowMap.Load(int4(int(tid.x), int(tid.y), int(tid.z), 0));
    if (!isfinite(z)) {
        z = 1.0;
    }
    z = clamp(z, 0.0, 1.0);
    gPyramidL0[uint3(tid.x, tid.y, tid.z)] = float4(z, z, z * z, z);
}
