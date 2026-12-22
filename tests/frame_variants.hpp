// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// The same rendered frame as another host would describe it: tests compare its shadows to the original.

#pragma once

#include "cynsm/core/test_scene.hpp"

#include <vector>

namespace cynsm::test {

inline RenderedFrame renderSmallFrame(uint32_t shadowMapRes = 256u, LightType type = LightType::DirectionalCsm,
                                      uint32_t cascadeCount = 2u) {
    SceneRenderOptions ro{};
    ro.width = 80u;
    ro.height = 60u;
    ro.shadowMapRes = shadowMapRes;
    ro.lightType = type;
    ro.cascadeCount = (type == LightType::DirectionalCsm) ? cascadeCount : 1u;
    ro.computeGroundTruth = false;
    return ShadowTestScene{}.render(ShadowTestScene::heroCamera(), ro);
}

// The frame of a host whose world has `unitsPerMeter` units in a meter (`frame` is in meters).
inline RenderedFrame inUnits(RenderedFrame frame, float unitsPerMeter) {
    for (auto& p : frame.worldPos) p = p * unitsPerMeter;
    for (auto& d : frame.linearDepth) d *= unitsPerMeter;
    LightDesc& light = frame.light;
    light.unitsPerMeter = unitsPerMeter;
    light.worldPosition = light.worldPosition * unitsPerMeter;
    light.lightWorldRadius *= unitsPerMeter;
    for (auto& c : light.cascades) {
        for (uint32_t row = 0u; row < 4u; ++row) {
            for (uint32_t col = 0u; col < 3u; ++col) c.worldToLightClip.m[row * 4u + col] /= unitsPerMeter;
        }
        for (float* distance : {&c.splitNear, &c.splitFar, &c.texelWorldSize, &c.depthRange, &c.zNear, &c.zFar}) {
            *distance *= unitsPerMeter;
        }
    }
    return frame;
}

// Two frames so close to the camera (5 cm) that the temporal pass compares their depths to its floor of
// 10 cm: 3 mm apart, the history is kept. Relative to their own depth it would be rejected.
struct CloseUp {
    static constexpr uint32_t kSize = 8u;
    TemporalConfig config{};
    std::vector<float> depth, prevDepth, shadow, prevShadow;
    std::vector<Vec3> normal;
    std::vector<Vec2> motion;

    explicit CloseUp(float unitsPerMeter)
        : depth(kSize * kSize, 0.05f * unitsPerMeter), prevDepth(kSize * kSize, 0.053f * unitsPerMeter),
          shadow(kSize * kSize, 1.0f), prevShadow(kSize * kSize, 0.5f), normal(kSize * kSize, Vec3{0.0f, 1.0f, 0.0f}),
          motion(kSize * kSize) {
        config.enabled = true;
        config.depthRejectRel = 0.04f;
        config.neighborhoodClamp = 1.0f;
    }
    [[nodiscard]] float expected() const noexcept {
        return 1.0f * (1.0f - config.historyWeight) + 0.5f * config.historyWeight;
    }
};

} // namespace cynsm::test
