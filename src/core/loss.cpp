// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/loss.hpp"
#include "cynsm/core/analytical.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cynsm {

namespace {

inline double charbonnierVal(double d, double eps) noexcept {
    return std::sqrt(d * d + eps * eps) - eps;
}

inline double charbonnierGrad(double d, double eps) noexcept {
    return d / std::sqrt(d * d + eps * eps);
}

inline bool isValidPixel(std::span<const uint8_t> mask, size_t idx) noexcept {
    return mask.empty() || mask[idx] != 0u;
}

} // namespace

Result<LossBreakdown> computeShadowLossAndGrad(
    std::span<const float> pred,
    std::span<const float> target,
    std::span<const uint8_t> validMask,
    uint32_t width,
    uint32_t height,
    const LossConfig& cfg,
    OutputMode outputMode,
    std::span<const float> adaptiveVis,
    std::span<float> dLdOutput) {
    if (auto st = validateLossConfig(cfg); !st.ok()) {
        return st;
    }
    if (width == 0u || height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "computeShadowLossAndGrad: width/height must be > 0");
    }
    const size_t nPix = static_cast<size_t>(width) * height;
    const uint32_t outDim = (outputMode == OutputMode::HybridFilter) ? 3u : 1u;
    if (pred.size() < nPix * outDim || dLdOutput.size() < nPix * outDim || target.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "computeShadowLossAndGrad: buffer span too small");
    }
    if (!validMask.empty() && validMask.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "computeShadowLossAndGrad: validMask span too small");
    }
    if (outputMode == OutputMode::HybridFilter && adaptiveVis.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "computeShadowLossAndGrad: adaptiveVis span too small");
    }

    // Step 1: Resolve scalar visibility V[i] and count valid pixels
    std::vector<double> vis(nPix, 0.0);
    uint32_t validCount = 0u;
    for (size_t i = 0; i < nPix; ++i) {
        if (isValidPixel(validMask, i)) {
            ++validCount;
        }
        if (outputMode == OutputMode::DirectVisibility) {
            vis[i] = static_cast<double>(pred[i]);
        } else {
            const double vDir = static_cast<double>(pred[i * 3u + 0u]);
            const double wPen = static_cast<double>(pred[i * 3u + 1u]);
            const double cCon = static_cast<double>(pred[i * 3u + 2u]);
            const double aVis = static_cast<double>(adaptiveVis[i]);
            const double blended = vDir * (1.0 - 0.5 * wPen) + aVis * (0.5 * wPen);
            const double contactScale = 0.5 + 0.5 * cCon;
            vis[i] = blended * contactScale;
        }
    }

    std::fill_n(dLdOutput.data(), nPix * outDim, 0.0f);
    LossBreakdown breakdown{};
    breakdown.validPixels = validCount;
    if (validCount == 0u) {
        return breakdown;
    }

    const double invN = 1.0 / static_cast<double>(validCount);
    const double bceEps = static_cast<double>(cfg.bceEpsilon);
    const double charbEps = static_cast<double>(cfg.charbonnierEps);
    const double gradEps = static_cast<double>(cfg.spatialGradEps);

    std::vector<double> dLdVis(nPix, 0.0);

    // Step 2: Per-pixel weighted BCE + Charbonnier L1 + Spatial Gradient (gather-form exact adjoint)
    double sumBce = 0.0;
    double sumCharb = 0.0;
    double sumSpatial = 0.0;

    for (uint32_t y = 0u; y < height; ++y) {
        for (uint32_t x = 0u; x < width; ++x) {
            const size_t idx = static_cast<size_t>(y) * width + x;
            if (!isValidPixel(validMask, idx)) {
                continue;
            }

            const double v = vis[idx];
            const double t = std::clamp(static_cast<double>(target[idx]), 0.0, 1.0);

            // Compute GT-only edge/penumbra importance weight (constant w.r.t. v)
            double gtGradMag = 0.0;
            if (x + 1u < width && isValidPixel(validMask, idx + 1u)) {
                gtGradMag += std::abs(static_cast<double>(target[idx + 1u]) - t);
            }
            if (y + 1u < height && isValidPixel(validMask, idx + width)) {
                gtGradMag += std::abs(static_cast<double>(target[idx + width]) - t);
            }
            const double penWeight = 4.0 * t * (1.0 - t);
            const double pixW = 1.0
                + static_cast<double>(cfg.penumbraBoost) * penWeight
                + static_cast<double>(cfg.contactEdgeBoost) * std::min(gtGradMag, 1.0);

            double dV = 0.0;

            // Binary Cross-Entropy
            if (cfg.bceWeight > 0.0f) {
                const double vc = std::clamp(v, bceEps, 1.0 - bceEps);
                const double bce = -(t * std::log(vc) + (1.0 - t) * std::log(1.0 - vc));
                sumBce += pixW * bce;
                if (v > bceEps && v < 1.0 - bceEps) {
                    const double dBce = (-t / vc) + ((1.0 - t) / (1.0 - vc));
                    dV += static_cast<double>(cfg.bceWeight) * pixW * dBce;
                }
            }

            // Charbonnier L1
            if (cfg.charbonnierWeight > 0.0f) {
                const double diff = v - t;
                sumCharb += pixW * charbonnierVal(diff, charbEps);
                dV += static_cast<double>(cfg.charbonnierWeight) * pixW * charbonnierGrad(diff, charbEps);
            }

            // Spatial Gradient Loss (gather form: exact adjoint without atomics)
            if (cfg.spatialGradWeight > 0.0f) {
                const double sgW = static_cast<double>(cfg.spatialGradWeight);
                // Right edge (x,y) -> (x+1,y): counted once in loss, contributes -rho'(dR) to (x,y)
                if (x + 1u < width && isValidPixel(validMask, idx + 1u)) {
                    const double tR = std::clamp(static_cast<double>(target[idx + 1u]), 0.0, 1.0);
                    const double dR = (vis[idx + 1u] - v) - (tR - t);
                    sumSpatial += charbonnierVal(dR, gradEps);
                    dV -= sgW * charbonnierGrad(dR, gradEps);
                }
                // Left edge (x-1,y) -> (x,y): contributes +rho'(dL) to (x,y)
                if (x > 0u && isValidPixel(validMask, idx - 1u)) {
                    const double tL = std::clamp(static_cast<double>(target[idx - 1u]), 0.0, 1.0);
                    const double dL = (v - vis[idx - 1u]) - (t - tL);
                    dV += sgW * charbonnierGrad(dL, gradEps);
                }
                // Down edge (x,y) -> (x,y+1): counted once in loss, contributes -rho'(dD) to (x,y)
                if (y + 1u < height && isValidPixel(validMask, idx + width)) {
                    const double tD = std::clamp(static_cast<double>(target[idx + width]), 0.0, 1.0);
                    const double dD = (vis[idx + width] - v) - (tD - t);
                    sumSpatial += charbonnierVal(dD, gradEps);
                    dV -= sgW * charbonnierGrad(dD, gradEps);
                }
                // Up edge (x,y-1) -> (x,y): contributes +rho'(dU) to (x,y)
                if (y > 0u && isValidPixel(validMask, idx - width)) {
                    const double tU = std::clamp(static_cast<double>(target[idx - width]), 0.0, 1.0);
                    const double dU = (v - vis[idx - width]) - (t - tU);
                    dV += sgW * charbonnierGrad(dU, gradEps);
                }
            }

            dLdVis[idx] = dV * invN;
        }
    }

    // Step 3: Chain rule back to network output (DirectVisibility or HybridFilter)
    for (size_t i = 0; i < nPix; ++i) {
        if (!isValidPixel(validMask, i)) {
            continue;
        }
        const double gV = dLdVis[i];
        if (outputMode == OutputMode::DirectVisibility) {
            dLdOutput[i] = static_cast<float>(gV);
        } else {
            const double vDir = static_cast<double>(pred[i * 3u + 0u]);
            const double wPen = static_cast<double>(pred[i * 3u + 1u]);
            const double cCon = static_cast<double>(pred[i * 3u + 2u]);
            const double aVis = static_cast<double>(adaptiveVis[i]);
            const double blended = vDir * (1.0 - 0.5 * wPen) + aVis * (0.5 * wPen);
            const double contactScale = 0.5 + 0.5 * cCon;

            dLdOutput[i * 3u + 0u] = static_cast<float>(gV * contactScale * (1.0 - 0.5 * wPen));
            dLdOutput[i * 3u + 1u] = static_cast<float>(gV * contactScale * 0.5 * (aVis - vDir));
            dLdOutput[i * 3u + 2u] = static_cast<float>(gV * 0.5 * blended);
        }
    }

    breakdown.bceLoss = sumBce * invN;
    breakdown.charbonnierLoss = sumCharb * invN;
    breakdown.spatialGradLoss = sumSpatial * invN;
    breakdown.totalLoss = static_cast<double>(cfg.bceWeight) * breakdown.bceLoss
        + static_cast<double>(cfg.charbonnierWeight) * breakdown.charbonnierLoss
        + static_cast<double>(cfg.spatialGradWeight) * breakdown.spatialGradLoss;
    return breakdown;
}

Result<FiniteDiffReport> checkShadowLossGradFiniteDiff(
    std::span<const float> pred,
    std::span<const float> target,
    std::span<const uint8_t> validMask,
    uint32_t width,
    uint32_t height,
    const LossConfig& cfg,
    OutputMode outputMode,
    std::span<const float> adaptiveVis,
    float eps,
    double relTolerance,
    double absTolerance) {
    const uint32_t outDim = (outputMode == OutputMode::HybridFilter) ? 3u : 1u;
    const size_t total = static_cast<size_t>(width) * height * outDim;
    std::vector<float> analyticGrad(total, 0.0f);
    auto baseRes = computeShadowLossAndGrad(
        pred, target, validMask, width, height, cfg, outputMode, adaptiveVis, analyticGrad);
    if (!baseRes.ok()) {
        return baseRes.status();
    }

    std::vector<float> perturbed(pred.begin(), pred.begin() + static_cast<std::ptrdiff_t>(total));
    std::vector<float> scratchGrad(total, 0.0f);

    FiniteDiffReport report{};
    report.checkedElements = static_cast<uint32_t>(total);
    report.passed = true;

    for (size_t i = 0; i < total; ++i) {
        const float orig = perturbed[i];
        perturbed[i] = orig + eps;
        auto plusRes = computeShadowLossAndGrad(
            perturbed, target, validMask, width, height, cfg, outputMode, adaptiveVis, scratchGrad);
        if (!plusRes.ok()) {
            return plusRes.status();
        }
        perturbed[i] = orig - eps;
        auto minusRes = computeShadowLossAndGrad(
            perturbed, target, validMask, width, height, cfg, outputMode, adaptiveVis, scratchGrad);
        if (!minusRes.ok()) {
            return minusRes.status();
        }
        perturbed[i] = orig;

        const double numGrad = (plusRes.value().totalLoss - minusRes.value().totalLoss) / (2.0 * static_cast<double>(eps));
        const double anaGrad = static_cast<double>(analyticGrad[i]);
        const double absErr = std::abs(anaGrad - numGrad);
        const double denom = std::max({std::abs(anaGrad), std::abs(numGrad), 1e-6});
        const double relErr = absErr / denom;

        if (absErr > report.maxAbsError) {
            report.maxAbsError = absErr;
            report.worstIndex = static_cast<uint32_t>(i);
        }
        if (relErr > report.maxRelError && absErr > absTolerance) {
            report.maxRelError = relErr;
        }
        if (absErr > absTolerance && relErr > relTolerance) {
            report.passed = false;
        }
    }

    return report;
}

} // namespace cynsm
