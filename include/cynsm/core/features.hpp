// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"
#include "cynsm/core/projection.hpp"
#include "cynsm/core/pyramid.hpp"

#include <array>
#include <span>

namespace cynsm {

// Smooth signed scale-adaptive compression: x / (|x| + scale) in (-1, 1).
[[nodiscard]] inline float compressSignedDelta(float deltaMeters, float scaleMeters) noexcept {
    const float s = std::max(scaleMeters, 1e-5f);
    return deltaMeters / (std::abs(deltaMeters) + s);
}

// Extracts the exact 32-float multi-scale Shadow Map feature vector for one receiver pixel.
// Matches cynsmExtractFeatures() in shaders/public/cynsm.slang bit-for-bit (within float rounding).
//
// Feature layout (32 floats = 2 x 16, zero padding waste for CoopVec/CoopMat/DP4a/FP16):
//   [0..8]   : 3x3 L0 raw unbiased signed depth deltas (fine contact scale)
//   [9..10]  : sub-texel fractional offset (fx, fy) in [-0.5, 0.5]
//   [11]     : N dot L in [0, 1]
//   [12]     : slopeMetric = compress(texelWorldSize * tan(theta), fineScale)
//   [13]     : lightRadiusNorm = clamp(lightAngularRadius / 0.15, 0, 1)
//   [14]     : texelSizeNorm = clamp(log2(1 + texelWorldSize * 100) / 8, 0, 1)
//   [15]     : screenDepthNorm = clamp(log2(1 + linearViewDepth) / 8, 0, 1)
//   [16..19] : Pyramid L1 (2x2) stats: dMin, dMean, std, chebyshevVis
//   [20..23] : Pyramid L2 (4x4) stats: dMin, dMean, std, chebyshevVis
//   [24..27] : Pyramid L3 (8x8) stats: dMin, dMean, std, chebyshevVis
//   [28]     : localBlockerRatio (slope-aware soft fraction of 3x3 blockers)
//   [29]     : penumbraTexelsNorm = clamp(log2(1 + estPenumbraTexels) / 5, 0, 1)
//   [30]     : adaptivePenumbraVis (deterministic inner+outer ring L0 bilinear PCF at estPenumbraTexels)
//   [31]     : penumbraRingGradient (innerVis - outerVis in [-1, 1], sharp contact vs wide penumbra cue)
// `linearViewDepth` is in meters, like the distances of `proj`.
void extractShadowFeatures(const ShadowProjection& proj,
                           const CpuShadowPyramid& pyramid,
                           float ndotl,
                           float linearViewDepth,
                           std::span<float, kFeatureDim> outFeatures) noexcept;

// Applies optional FeatureNormalization in-place (and sanitizes non-finite values to 0).
void applyFeatureNormalization(std::span<float, kFeatureDim> features,
                               const FeatureNormalization& norm) noexcept;

} // namespace cynsm
