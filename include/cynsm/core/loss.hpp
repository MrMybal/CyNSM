// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"

#include <cstdint>
#include <span>

namespace cynsm {

struct LossBreakdown {
    double totalLoss = 0.0;
    double bceLoss = 0.0;
    double charbonnierLoss = 0.0;
    double spatialGradLoss = 0.0;
    uint32_t validPixels = 0u;
};

// Computes combined shadow reconstruction loss and exact analytical output gradient dL/dOutput
// for a 2D tile/image of width x height pixels (validMask optional: 1 = foreground, 0 = sky/skip).
//
// Supported output modes:
//   - DirectVisibility: pred has W*H floats (V in [0,1]); dLdOutput has W*H floats.
//   - HybridFilter: pred has 3*W*H floats (v_dir, w_pen, c_contact); adaptiveVis has W*H floats
//     (feature[30]); dLdOutput has 3*W*H floats.
//
// The output gradient is already normalized by 1 / max(validPixels, 1) so it plugs directly into
// CyNNL 0.4.0's CpuNetwork::trainStepFromOutputGrad(..., gradScale = 1.0f) and
// VkNetwork::recordTrainBackward(..., gradScale = 1.0f).
[[nodiscard]] Result<LossBreakdown> computeShadowLossAndGrad(
    std::span<const float> pred,
    std::span<const float> target,
    std::span<const uint8_t> validMask,
    uint32_t width,
    uint32_t height,
    const LossConfig& cfg,
    OutputMode outputMode,
    std::span<const float> adaptiveVis,
    std::span<float> dLdOutput);

struct FiniteDiffReport {
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    uint32_t checkedElements = 0u;
    uint32_t worstIndex = 0u;
    bool passed = false;
};

// Verifies computeShadowLossAndGrad() analytical gradient against central finite differences.
[[nodiscard]] Result<FiniteDiffReport> checkShadowLossGradFiniteDiff(
    std::span<const float> pred,
    std::span<const float> target,
    std::span<const uint8_t> validMask,
    uint32_t width,
    uint32_t height,
    const LossConfig& cfg,
    OutputMode outputMode = OutputMode::DirectVisibility,
    std::span<const float> adaptiveVis = {},
    float eps = 1e-4f,
    double relTolerance = 2e-2,
    double absTolerance = 2e-4);

} // namespace cynsm
