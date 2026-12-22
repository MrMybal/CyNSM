// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/features.hpp"

#include <algorithm>
#include <cmath>

namespace cynsm {

namespace {

inline float smoothstep01(float edge0, float edge1, float x) noexcept {
    const float t = std::clamp((x - edge0) / std::max(edge1 - edge0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float chebyshevVisibility(float zRec, float zMean, float zMeanSq, float minVar) noexcept {
    if (zRec <= zMean) {
        return 1.0f;
    }
    const float variance = std::max(zMeanSq - zMean * zMean, minVar);
    const float d = zRec - zMean;
    return variance / (variance + d * d);
}

} // namespace

void extractShadowFeatures(const ShadowProjection& proj,
                           const CpuShadowPyramid& pyramid,
                           float ndotl,
                           float linearViewDepth,
                           std::span<float, kFeatureDim> outFeatures) noexcept {
    const float clNdotl = std::clamp(std::isfinite(ndotl) ? ndotl : 0.0f, 0.0f, 1.0f);
    const float w0 = static_cast<float>(pyramid.width(0u));
    const float h0 = static_cast<float>(pyramid.height(0u));
    const float u = std::clamp(proj.u, 0.0f, 1.0f);
    const float v = std::clamp(proj.v, 0.0f, 1.0f);

    const TexelRect texels0 = pyramid.texelRect(0u, proj.mapRect);

    const float texX = u * w0 - 0.5f;
    const float texY = v * h0 - 0.5f;
    const int32_t ix = static_cast<int32_t>(std::floor(texX + 0.5f));
    const int32_t iy = static_cast<int32_t>(std::floor(texY + 0.5f));
    const float fx = std::clamp(texX - static_cast<float>(ix), -0.5f, 0.5f);
    const float fy = std::clamp(texY - static_cast<float>(iy), -0.5f, 0.5f);

    const float depthRange = std::max(proj.depthRange, 1e-3f);
    const float texelMeters = std::max(proj.texelWorldSize, 1e-4f);
    const float fineScale = std::max(texelMeters * 1.5f, 0.02f);
    const float coarseScale = std::max(texelMeters * 16.0f, 0.5f);

    const float sinTheta = std::sqrt(std::max(1.0f - clNdotl * clNdotl, 0.0f));
    const float tanTheta = sinTheta / std::max(clNdotl, 0.08f);
    const float slopeStepMeters = texelMeters * tanTheta;
    const float slopeBiasMeters = std::min(1.35f * slopeStepMeters + 0.002f, 0.25f * depthRange);
    const float slopeBiasNorm = slopeBiasMeters / depthRange;
    const float minVar = std::max((slopeBiasNorm * slopeBiasNorm) * 0.25f, 1e-7f);

    // [0..8] Raw unbiased 3x3 L0 signed depth deltas + local blocker stats
    float localBlockerSum = 0.0f;
    float localBlockerDistSum = 0.0f;
    float localBlockerWeightSum = 0.0f;

    uint32_t tapIdx = 0u;
    for (int32_t dy = -1; dy <= 1; ++dy) {
        for (int32_t dx = -1; dx <= 1; ++dx) {
            const float zSm = pyramid.fetchClamped(0u, ix + dx, iy + dy, texels0).zMin;
            const float deltaMeters = (proj.receiverDepth - zSm) * depthRange;
            outFeatures[tapIdx++] = compressSignedDelta(deltaMeters, fineScale);

            const float wBlock = smoothstep01(0.0f, fineScale, deltaMeters - slopeBiasMeters);
            localBlockerSum += wBlock;
            if (deltaMeters > slopeBiasMeters) {
                localBlockerDistSum += deltaMeters * wBlock;
                localBlockerWeightSum += wBlock;
            }
        }
    }

    // [9..10] Sub-texel fractional offsets
    outFeatures[9] = fx;
    outFeatures[10] = fy;

    // [11..15] Surface slope, light physical size, texel world footprint, view distance
    outFeatures[11] = clNdotl;
    outFeatures[12] = compressSignedDelta(slopeStepMeters, fineScale);
    outFeatures[13] = std::clamp(proj.lightAngularRadius / 0.15f, 0.0f, 1.0f);
    outFeatures[14] = std::clamp(std::log2(1.0f + texelMeters * 100.0f) / 8.0f, 0.0f, 1.0f);
    outFeatures[15] = std::clamp(std::log2(1.0f + std::max(linearViewDepth, 0.0f)) / 8.0f, 0.0f, 1.0f);

    // [16..27] Multi-scale Shadow Map Pyramid stats at L1 (2x2), L2 (4x4), L3 (8x8)
    const float zBiased = proj.receiverDepth - slopeBiasNorm;
    float blockerDistAcc = localBlockerDistSum;
    float blockerWeightAcc = localBlockerWeightSum;

    for (uint32_t lvl = 1u; lvl <= 3u; ++lvl) {
        const PyramidTexel s = pyramid.sampleBilinear(lvl, u, v, proj.mapRect);
        const float dMinMeters = (proj.receiverDepth - s.zMin) * depthRange;
        const float dMeanMeters = (proj.receiverDepth - s.zMean) * depthRange;
        const float var = std::max(s.zMeanSq - s.zMean * s.zMean, 0.0f);
        const float stdMeters = std::sqrt(var) * depthRange;
        const float cheb = chebyshevVisibility(zBiased, s.zMean, s.zMeanSq, minVar);

        const uint32_t base = 16u + (lvl - 1u) * 4u;
        outFeatures[base + 0u] = compressSignedDelta(dMinMeters, coarseScale);
        outFeatures[base + 1u] = compressSignedDelta(dMeanMeters, coarseScale);
        outFeatures[base + 2u] = compressSignedDelta(stdMeters, coarseScale);
        outFeatures[base + 3u] = cheb;

        if (dMinMeters > slopeBiasMeters) {
            const float lvlW = (lvl == 1u) ? 2.0f : ((lvl == 2u) ? 1.0f : 0.6f);
            const float estD = std::max(dMeanMeters, 0.85f * dMinMeters);
            if (estD > slopeBiasMeters) {
                blockerDistAcc += estD * lvlW;
                blockerWeightAcc += lvlW;
            }
        }
    }

    // Also inspect L4 (16x16) min blocker when closer levels saw no blocker (wide penumbra tail)
    if (blockerWeightAcc <= 1e-4f) {
        const PyramidTexel s4 = pyramid.sampleBilinear(4u, u, v, proj.mapRect);
        const float dMin4 = (proj.receiverDepth - s4.zMin) * depthRange;
        if (dMin4 > slopeBiasMeters) {
            blockerDistAcc += 0.85f * dMin4;
            blockerWeightAcc += 1.0f;
        }
    }

    const float pyrBlockerMeters = (blockerWeightAcc > 1e-4f) ? (blockerDistAcc / blockerWeightAcc) : 0.0f;

    // [28] Local slope-aware blocker ratio
    outFeatures[28] = localBlockerSum * (1.0f / 9.0f);

    // [29] Similar-triangles penumbra width estimate (in shadow-map texels)
    const float tanAlpha = std::tan(std::clamp(proj.lightAngularRadius, 0.0f, 0.5f));
    const float estPenumbraTexels = std::clamp((pyrBlockerMeters * tanAlpha) / texelMeters, 0.0f, 32.0f);
    outFeatures[29] = std::clamp(std::log2(1.0f + estPenumbraTexels) / 5.0f, 0.0f, 1.0f);

    // [30..31] Deterministic zero-noise multi-ring L0 penumbra coverage at 0.45*r and 1.0*r
    // (1 cache-friendly fetch per tap: replaces random PCSS blocker search + VSM light bleeding)
    auto sampleL0Vis = [&](float su, float sv) noexcept -> float {
        const int32_t sx = static_cast<int32_t>(std::floor(std::clamp(su, 0.0f, 1.0f) * w0));
        const int32_t sy = static_cast<int32_t>(std::floor(std::clamp(sv, 0.0f, 1.0f) * h0));
        const float zSm = pyramid.fetchClamped(0u, sx, sy, texels0).zMin;
        const float dM = (proj.receiverDepth - zSm) * depthRange;
        return 1.0f - smoothstep01(0.0f, 0.65f * fineScale, dM - slopeBiasMeters);
    };

    const float rOuter = std::clamp(estPenumbraTexels, 0.65f, 14.0f);
    const float rInner = 0.45f * rOuter;
    const float invW0 = 1.0f / w0;
    const float invH0 = 1.0f / h0;
    const float diag = 0.70710678f;

    const float outerVis = 0.125f * (
        sampleL0Vis(u + rOuter * invW0, v) +
        sampleL0Vis(u - rOuter * invW0, v) +
        sampleL0Vis(u, v + rOuter * invH0) +
        sampleL0Vis(u, v - rOuter * invH0) +
        sampleL0Vis(u + rOuter * diag * invW0, v + rOuter * diag * invH0) +
        sampleL0Vis(u - rOuter * diag * invW0, v + rOuter * diag * invH0) +
        sampleL0Vis(u + rOuter * diag * invW0, v - rOuter * diag * invH0) +
        sampleL0Vis(u - rOuter * diag * invW0, v - rOuter * diag * invH0));

    const float innerVis = 0.2f * (
        sampleL0Vis(u, v) +
        sampleL0Vis(u + rInner * diag * invW0, v + rInner * diag * invH0) +
        sampleL0Vis(u - rInner * diag * invW0, v + rInner * diag * invH0) +
        sampleL0Vis(u + rInner * diag * invW0, v - rInner * diag * invH0) +
        sampleL0Vis(u - rInner * diag * invW0, v - rInner * diag * invH0));

    outFeatures[30] = std::clamp(0.5f * (innerVis + outerVis), 0.0f, 1.0f);
    outFeatures[31] = std::clamp(innerVis - outerVis, -1.0f, 1.0f);
}

void applyFeatureNormalization(std::span<float, kFeatureDim> features,
                               const FeatureNormalization& norm) noexcept {
    for (uint32_t i = 0u; i < kFeatureDim; ++i) {
        float x = features[i];
        if (!std::isfinite(x)) {
            x = 0.0f;
        }
        if (norm.enabled != 0u) {
            x = (x - norm.mean[i]) * norm.invStd[i];
            if (!std::isfinite(x)) {
                x = 0.0f;
            }
        }
        features[i] = x;
    }
}

} // namespace cynsm
