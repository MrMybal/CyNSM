// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/projection.hpp"
#include "cynsm/core/pyramid.hpp"

#include <cstdint>

namespace cynsm {

// Slope-scaled depth bias in normalized [0, 1] shadow map depth units.
[[nodiscard]] float computeAnalyticalBias(const ShadowProjection& proj, float ndotl) noexcept;

// Raw 1-tap shadow map test (baseline reference showing aliasing / acne / hard edges).
[[nodiscard]] float evaluateHardShadowMap(const ShadowProjection& proj,
                                          const CpuShadowPyramid& pyramid,
                                          float ndotl) noexcept;

// 16-tap Vogel-disk PCF (interleaved gradient noise rotation per pixel).
[[nodiscard]] float evaluatePcf16(const ShadowProjection& proj,
                                  const CpuShadowPyramid& pyramid,
                                  float ndotl,
                                  uint32_t pixelX,
                                  uint32_t pixelY,
                                  float filterRadiusTexels = 2.0f) noexcept;

// Analytical PCSS (16-tap blocker search + similar-triangles penumbra + 16-tap Vogel PCF).
// Matches cynsmEvalAnalyticalPcss() in shaders/public/cynsm.slang.
[[nodiscard]] float evaluateAnalyticalPcss(const ShadowProjection& proj,
                                           const CpuShadowPyramid& pyramid,
                                           float ndotl,
                                           uint32_t pixelX,
                                           uint32_t pixelY) noexcept;

// Differentiable HybridFilter combination (OutputMode::HybridFilter):
// combines (directVis, penumbraWeight, contactFactor) with adaptivePenumbraVis (feature[30]).
[[nodiscard]] float combineHybridVisibility(float directVis,
                                            float penumbraWeight,
                                            float contactFactor,
                                            float adaptivePenumbraVis) noexcept;

} // namespace cynsm
