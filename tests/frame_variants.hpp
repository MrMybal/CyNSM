// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// The same rendered frame as another host would describe it: tests compare its shadows to the original.

#pragma once

#include "cynsm/core/test_scene.hpp"

#include <cmath>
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

// Pixels all over one shadow map, its borders included: one half lit, the other half in the shadow of the
// whole map. ShadowTestScene keeps what it renders away from the borders.
inline RenderedFrame renderWholeMap(uint32_t shadowMapRes = 128u) {
    RenderedFrame f{};
    f.width = 130u;
    f.height = 65u;
    f.light.directionToLight = {0.0f, 0.0f, -1.0f};
    f.light.lightAngularRadius = 0.2f; // wide filters
    CascadeDesc& c = f.light.cascades[0]; // identity: x and y of the world in [-1, 1], z is the depth
    c.texelWorldSize = 0.05f;
    c.depthRange = 40.0f;
    c.width = shadowMapRes;
    c.height = shadowMapRes;
    f.shadowMaps.resize(1u);
    f.shadowMaps[0].resize(static_cast<size_t>(shadowMapRes) * shadowMapRes, 0.9f);
    f.pyramids.resize(1u);
    (void)f.pyramids[0].build(f.shadowMaps[0], shadowMapRes, shadowMapRes);
    for (uint32_t y = 0u; y < f.height; ++y) {
        for (uint32_t x = 0u; x < f.width; ++x) {
            f.worldPos.push_back({static_cast<float>(x % 65u) / 32.0f - 1.0f, static_cast<float>(y) / 32.0f - 1.0f,
                                  x < 65u ? 0.85f : 0.95f});
            f.worldNormal.push_back(normalize({0.3f, 0.2f, -1.0f}));
            f.linearDepth.push_back(5.0f);
            f.motionVectors.push_back({});
        }
    }
    return f;
}

// renderWholeMap() with two cascades of which `tight` covers only the middle of the pixels it is chosen
// for: the first one before its split, or the second one in the blend band. The pixels out of it must get
// the shadows of the other cascade, which `other` has alone.
struct TightCascade {
    RenderedFrame frame;
    RenderedFrame other;
    std::vector<uint8_t> outOfTight;

    explicit TightCascade(uint32_t tight) : frame(renderWholeMap()) {
        LightDesc& light = frame.light;
        light.cascadeCount = 2u;
        light.cascadeBlendFraction = 0.2f;
        light.cascades[1] = light.cascades[0];
        light.cascades[0].splitFar = light.cascades[1].splitNear = 10.0f;
        light.cascades[tight].worldToLightClip.m[0] = light.cascades[tight].worldToLightClip.m[5] = 2.0f;
        light.cascades[tight].texelWorldSize *= 0.5f;
        for (auto& d : frame.linearDepth) d = (tight == 0u) ? 5.0f : 9.5f;
        frame.shadowMaps.push_back(frame.shadowMaps[0]);
        frame.pyramids.push_back(frame.pyramids[0]);
        other = frame;
        other.light.cascadeCount = 1u;
        other.light.cascades[0] = light.cascades[1u - tight];
        for (const Vec3& p : frame.worldPos) outOfTight.push_back(std::abs(p.x) > 0.5f || std::abs(p.y) > 0.5f);
    }
};

// One cascade that covers only the middle of the pixels. Every other row faces away from the light.
inline RenderedFrame renderPastLastCascade() {
    RenderedFrame f = renderWholeMap();
    f.light.cascades[0].worldToLightClip.m[0] = f.light.cascades[0].worldToLightClip.m[5] = 2.0f;
    for (size_t i = 0; i < f.worldNormal.size(); ++i) {
        if ((i / f.width) % 2u == 1u) f.worldNormal[i] = -f.worldNormal[i];
    }
    return f;
}

// A spot light whose cone, 15 degrees around its axis, is narrower than its shadow map.
struct SpotCone {
    RenderedFrame frame = renderSmallFrame(128u, LightType::SpotPerspective);
    RenderedFrame withoutCone = frame;
    std::vector<uint8_t> outOfCone; // the sky is not in it
    size_t outCount = 0u;

    SpotCone() {
        const float outerCos = std::cos(0.2617994f);
        const Vec3 axis = normalize(Vec3{0.0f, 0.5f, 0.0f} - frame.light.worldPosition); // where the scene aims it
        frame.light.spotOuterCos = outerCos;
        withoutCone.light.spotOuterCos = 0.0f;
        for (size_t i = 0; i < frame.worldPos.size(); ++i) {
            const bool out = frame.linearDepth[i] > 0.0f &&
                             dot(axis, normalize(frame.worldPos[i] - frame.light.worldPosition)) < outerCos;
            outOfCone.push_back(out ? 1u : 0u);
            outCount += out ? 1u : 0u;
        }
    }

    // Pixels of `visibility` that are not dark out of the cone, or not as without a cone inside of it.
    [[nodiscard]] size_t countWrong(const std::vector<float>& visibility, const std::vector<float>& noCone) const {
        size_t wrong = 0u;
        for (size_t i = 0; i < visibility.size(); ++i) wrong += visibility[i] != (outOfCone[i] != 0u ? 0.0f : noCone[i]);
        return wrong;
    }
};

// The frame of a host that keeps its shadow maps in the tiles of a 2 x 2 atlas. A tile without a cascade
// is full of the nearest depth: read by mistake, it is a shadow.
inline RenderedFrame inAtlas(RenderedFrame frame) {
    const uint32_t w = frame.light.cascades[0].width, h = frame.light.cascades[0].height;
    Vector<float> atlas(static_cast<size_t>(2u * w) * (2u * h), 0.0f);
    for (uint32_t c = 0u; c < frame.light.cascadeCount; ++c) {
        const uint32_t tile = 3u - c; // cascade 0 is not in the corner where a wrong offset goes unnoticed
        const uint32_t left = (tile % 2u) * w, top = (tile / 2u) * h;
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                atlas[static_cast<size_t>(top + y) * (2u * w) + left + x] = frame.shadowMaps[c][static_cast<size_t>(y) * w + x];
            }
        }
        auto& cd = frame.light.cascades[c];
        cd.width = 2u * w;
        cd.height = 2u * h;
        cd.uvMinX = 0.5f * static_cast<float>(tile % 2u);
        cd.uvMinY = 0.5f * static_cast<float>(tile / 2u);
        cd.uvScaleX = 0.5f;
        cd.uvScaleY = 0.5f;
    }
    CpuShadowPyramid pyramid;
    (void)pyramid.build(atlas, 2u * w, 2u * h);
    for (uint32_t c = 0u; c < frame.light.cascadeCount; ++c) {
        frame.shadowMaps[c] = atlas;
        frame.pyramids[c] = pyramid;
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
