// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/analytical.hpp"

#include <algorithm>
#include <cmath>

namespace cynsm {

namespace {

inline constexpr float kGoldenAngle = 2.39996322972865332f;
inline constexpr float kTwoPi = 6.28318530717958648f;

inline float interleavedGradientNoise(uint32_t x, uint32_t y) noexcept {
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    const float v = 52.9829189f * std::fmod(0.06711056f * fx + 0.00583715f * fy, 1.0f);
    return v - std::floor(v);
}

inline Vec2 vogelDiskSample(uint32_t index, uint32_t count, float phi) noexcept {
    const float r = std::sqrt((static_cast<float>(index) + 0.5f) / static_cast<float>(count));
    const float theta = static_cast<float>(index) * kGoldenAngle + phi;
    return {r * std::cos(theta), r * std::sin(theta)};
}

} // namespace

float computeAnalyticalBias(const ShadowProjection& proj, float ndotl) noexcept {
    const float clNdotl = std::clamp(ndotl, 0.0f, 1.0f);
    const float sinTheta = std::sqrt(std::max(1.0f - clNdotl * clNdotl, 0.0f));
    const float tanTheta = std::min(sinTheta / std::max(clNdotl, 0.05f), 8.0f);
    const float biasMeters = proj.texelWorldSize * (0.75f + 1.25f * tanTheta);
    return biasMeters / std::max(proj.depthRange, 1e-3f);
}

float evaluateHardShadowMap(const ShadowProjection& proj,
                            const CpuShadowPyramid& pyramid,
                            float ndotl) noexcept {
    if (!proj.inside) {
        return 1.0f;
    }
    if (ndotl <= 0.0f) {
        return 0.0f;
    }
    const int32_t x = static_cast<int32_t>(std::floor(proj.u * static_cast<float>(pyramid.width(0u))));
    const int32_t y = static_cast<int32_t>(std::floor(proj.v * static_cast<float>(pyramid.height(0u))));
    const float zSm = pyramid.fetchClamped(0u, x, y, pyramid.texelRect(0u, proj.mapRect)).zMin;
    const float bias = computeAnalyticalBias(proj, ndotl);
    return (proj.receiverDepth - bias <= zSm) ? 1.0f : 0.0f;
}

float evaluatePcf16(const ShadowProjection& proj,
                    const CpuShadowPyramid& pyramid,
                    float ndotl,
                    uint32_t pixelX,
                    uint32_t pixelY,
                    float filterRadiusTexels) noexcept {
    if (!proj.inside) {
        return 1.0f;
    }
    if (ndotl <= 0.0f) {
        return 0.0f;
    }
    const float invW = 1.0f / static_cast<float>(pyramid.width(0u));
    const float invH = 1.0f / static_cast<float>(pyramid.height(0u));
    const float bias = computeAnalyticalBias(proj, ndotl);
    const float phi = interleavedGradientNoise(pixelX, pixelY) * kTwoPi;

    const TexelRect texels = pyramid.texelRect(0u, proj.mapRect);
    float lit = 0.0f;
    constexpr uint32_t kTaps = 16u;
    for (uint32_t i = 0u; i < kTaps; ++i) {
        const Vec2 off = vogelDiskSample(i, kTaps, phi);
        const float su = std::clamp(proj.u + off.x * filterRadiusTexels * invW, 0.0f, 1.0f);
        const float sv = std::clamp(proj.v + off.y * filterRadiusTexels * invH, 0.0f, 1.0f);
        const int32_t tx = static_cast<int32_t>(std::floor(su * static_cast<float>(pyramid.width(0u))));
        const int32_t ty = static_cast<int32_t>(std::floor(sv * static_cast<float>(pyramid.height(0u))));
        const float zSm = pyramid.fetchClamped(0u, tx, ty, texels).zMin;
        lit += (proj.receiverDepth - bias <= zSm) ? 1.0f : 0.0f;
    }
    return lit * (1.0f / static_cast<float>(kTaps));
}

float evaluateAnalyticalPcss(const ShadowProjection& proj,
                             const CpuShadowPyramid& pyramid,
                             float ndotl,
                             uint32_t pixelX,
                             uint32_t pixelY) noexcept {
    if (!proj.inside) {
        return 1.0f;
    }
    if (ndotl <= 0.0f) {
        return 0.0f;
    }
    const float w = static_cast<float>(pyramid.width(0u));
    const float h = static_cast<float>(pyramid.height(0u));
    const float invW = 1.0f / w;
    const float invH = 1.0f / h;
    const float bias = computeAnalyticalBias(proj, ndotl);
    const float phi = interleavedGradientNoise(pixelX, pixelY) * kTwoPi;
    const float tanAlpha = std::tan(std::clamp(proj.lightAngularRadius, 0.0f, 0.5f));

    // Phase 1: 16-tap blocker search (search radius scales with light angular radius)
    const float searchRadiusTex = std::clamp((4.0f * tanAlpha) / std::max(proj.texelWorldSize, 1e-4f), 2.0f, 16.0f);
    const TexelRect texels = pyramid.texelRect(0u, proj.mapRect);
    float blockerDepthSum = 0.0f;
    uint32_t blockerCount = 0u;

    constexpr uint32_t kBlockerTaps = 16u;
    for (uint32_t i = 0u; i < kBlockerTaps; ++i) {
        const Vec2 off = vogelDiskSample(i, kBlockerTaps, phi);
        const float su = std::clamp(proj.u + off.x * searchRadiusTex * invW, 0.0f, 1.0f);
        const float sv = std::clamp(proj.v + off.y * searchRadiusTex * invH, 0.0f, 1.0f);
        const int32_t tx = static_cast<int32_t>(std::floor(su * w));
        const int32_t ty = static_cast<int32_t>(std::floor(sv * h));
        const float zSm = pyramid.fetchClamped(0u, tx, ty, texels).zMin;
        if (zSm < proj.receiverDepth - bias) {
            blockerDepthSum += zSm;
            ++blockerCount;
        }
    }

    if (blockerCount == 0u) {
        return 1.0f;
    }

    // Phase 2: Similar-triangles penumbra width in texels
    const float avgBlockerDepth = blockerDepthSum / static_cast<float>(blockerCount);
    const float blockerDistMeters = std::max(proj.receiverDepth - avgBlockerDepth, 0.0f) * proj.depthRange;
    const float penumbraTex = std::clamp(
        (blockerDistMeters * tanAlpha) / std::max(proj.texelWorldSize, 1e-4f),
        0.5f, 18.0f);

    // Phase 3: 16-tap variable-radius PCF
    return evaluatePcf16(proj, pyramid, ndotl, pixelX, pixelY, penumbraTex);
}

float combineHybridVisibility(float directVis,
                              float penumbraWeight,
                              float contactFactor,
                              float adaptivePenumbraVis) noexcept {
    // Differentiable blend between direct neural visibility and multi-scale adaptive visibility,
    // modulated by learned contact occlusion factor (0.5..1.0 multiplier).
    const float blended = directVis * (1.0f - 0.5f * penumbraWeight) +
                          adaptivePenumbraVis * (0.5f * penumbraWeight);
    const float contactScale = 0.5f + 0.5f * contactFactor;
    return std::clamp(blended * contactScale, 0.0f, 1.0f);
}

} // namespace cynsm
