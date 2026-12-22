// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/cpu_session.hpp"
#include "cynsm/core/analytical.hpp"
#include "cynsm/core/features.hpp"
#include "cynsm/core/projection.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace cynsm {

Result<CpuNsmSession> CpuNsmSession::create(const NsmConfig& cfg) {
    NsmConfig resolved = cfg;
    applyPresetDefaults(resolved);
    if (auto st = validateConfig(resolved); !st.ok()) {
        return st;
    }

    auto netRes = cynnl::CpuNetwork::create(makeNetworkConfig(resolved));
    if (!netRes.ok()) {
        return netRes.status();
    }

    CpuNsmSession s{};
    s.config_ = resolved;
    s.metadata_.preset = static_cast<uint32_t>(resolved.preset);
    s.metadata_.outputMode = static_cast<uint32_t>(resolved.outputMode);
    s.network_ = std::move(netRes.value());
    return s;
}

Result<CpuNsmSession> CpuNsmSession::fromModel(CynsmModel model) {
    if (auto st = validateConfig(model.config); !st.ok()) {
        return st;
    }
    CpuNsmSession s{};
    s.config_ = model.config;
    s.metadata_ = model.metadata;
    s.norm_ = model.normalization;
    s.network_ = std::move(model.network);
    return s;
}

Result<CpuNsmSession> CpuNsmSession::load(const std::filesystem::path& path) {
    auto modelRes = loadCynsmFromFile(path);
    if (!modelRes.ok()) {
        return modelRes.status();
    }
    return fromModel(std::move(modelRes.value()));
}

Status CpuNsmSession::save(const std::filesystem::path& path, cynnl::SaveFlags flags) const {
    return saveCynsmToFile(config_, metadata_, norm_, network_, path, flags);
}

Status CpuNsmSession::extractFrameFeatures(const GBufferView& gbuf,
                                           const LightDesc& light,
                                           std::span<const CpuShadowPyramid> cascadePyramids,
                                           std::span<float> outFeatures,
                                           std::span<uint8_t> outValidMask,
                                           std::span<float> outAdaptiveVis) const {
    if (auto st = validateLightDesc(light); !st.ok()) {
        return st;
    }
    if (gbuf.width == 0u || gbuf.height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "extractFrameFeatures: empty GBuffer");
    }
    const size_t nPix = static_cast<size_t>(gbuf.width) * gbuf.height;
    if (gbuf.worldPos.size() < nPix || gbuf.worldNormal.size() < nPix || gbuf.linearDepth.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "extractFrameFeatures: GBuffer spans too small");
    }
    if (cascadePyramids.size() < light.cascadeCount) {
        return Status::error(StatusCode::InvalidArgument, "extractFrameFeatures: missing cascade pyramids");
    }
    for (uint32_t c = 0u; c < light.cascadeCount; ++c) {
        if (!cascadePyramids[c].valid()) {
            return Status::error(StatusCode::InvalidArgument, "extractFrameFeatures: invalid cascade pyramid");
        }
    }
    if (outFeatures.size() < nPix * kFeatureDim || outValidMask.size() < nPix || outAdaptiveVis.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "extractFrameFeatures: output spans too small");
    }

    const float toMeters = metersPerUnit(light);
    cynnl::parallelFor(static_cast<uint32_t>(nPix), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t idx = begin; idx < end; ++idx) {
            const float linDepth = gbuf.linearDepth[idx];
            auto featSpan = std::span<float, kFeatureDim>(outFeatures.data() + static_cast<size_t>(idx) * kFeatureDim,
                                                          kFeatureDim);
            if (!(linDepth > 0.0f && std::isfinite(linDepth)) || !insideSpotCone(light, gbuf.worldPos[idx])) {
                std::fill(featSpan.begin(), featSpan.end(), 0.0f);
                outValidMask[idx] = 0u;
                outAdaptiveVis[idx] = 1.0f;
                continue;
            }

            const Vec3 pos = gbuf.worldPos[idx];
            const Vec3 norm = normalize(gbuf.worldNormal[idx]);
            const Vec3 toLight = computeDirectionToLight(light, pos);
            const float ndotl = std::max(dot(norm, toLight), 0.0f);

            const CascadeLookup cascades = projectToCascades(light, linDepth, pos);
            const ShadowProjection& p0 = cascades.primary;
            if (!p0.inside) {
                std::fill(featSpan.begin(), featSpan.end(), 0.0f);
                outValidMask[idx] = 0u;
                outAdaptiveVis[idx] = 1.0f;
                continue;
            }

            extractShadowFeatures(p0, cascadePyramids[p0.cascadeIndex], ndotl, linDepth * toMeters, featSpan);
            if (cascades.blendFactor > 0.0f) {
                const ShadowProjection& p1 = cascades.secondary;
                std::array<float, kFeatureDim> f1{};
                extractShadowFeatures(p1, cascadePyramids[p1.cascadeIndex], ndotl, linDepth * toMeters, f1);
                const float b = cascades.blendFactor;
                for (uint32_t k = 0u; k < kFeatureDim; ++k) {
                    featSpan[k] = featSpan[k] * (1.0f - b) + f1[k] * b;
                }
            }

            outAdaptiveVis[idx] = featSpan[30];
            applyFeatureNormalization(featSpan, norm_);
            outValidMask[idx] = 1u;
        }
    });

    return Status::success();
}

void CpuNsmSession::applyTemporalStabilization(const GBufferView& gbuf,
                                               std::span<const float> currentShadow,
                                               const TemporalHistoryView& history,
                                               const TemporalConfig& temporalCfg,
                                               std::span<float> outStabilized,
                                               float unitsPerMeter) {
    const uint32_t w = gbuf.width;
    const uint32_t h = gbuf.height;
    const size_t nPix = static_cast<size_t>(w) * h;
    if (!temporalCfg.enabled || !history.valid || gbuf.motionVectors.size() < nPix) {
        std::copy_n(currentShadow.data(), nPix, outStabilized.data());
        return;
    }

    const float minDepth = 0.1f * unitsPerMeter;
    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                const float currV = currentShadow[idx];
                const float currD = gbuf.linearDepth[idx];
                if (!(currD > 0.0f && std::isfinite(currD))) {
                    outStabilized[idx] = currV;
                    continue;
                }

                const Vec2 mv = gbuf.motionVectors[idx];
                const float prevU = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) + mv.x;
                const float prevV = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) + mv.y;
                if (prevU < 0.0f || prevU >= 1.0f || prevV < 0.0f || prevV >= 1.0f) {
                    outStabilized[idx] = currV;
                    continue;
                }

                // Bilinear sample history shadow & nearest-depth/normal disocclusion test
                const float fx = prevU * static_cast<float>(w) - 0.5f;
                const float fy = prevV * static_cast<float>(h) - 0.5f;
                const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, static_cast<int32_t>(w) - 1);
                const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(fy)), 0, static_cast<int32_t>(h) - 1);
                const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(w) - 1);
                const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(h) - 1);
                const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
                const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

                const int32_t nx = std::clamp(static_cast<int32_t>(std::floor(prevU * static_cast<float>(w))), 0,
                                              static_cast<int32_t>(w) - 1);
                const int32_t ny = std::clamp(static_cast<int32_t>(std::floor(prevV * static_cast<float>(h))), 0,
                                              static_cast<int32_t>(h) - 1);
                const size_t nIdx = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);

                const float prevD = history.prevLinearDepth[nIdx];
                const Vec3 currN = normalize(gbuf.worldNormal[idx]);
                const Vec3 prevN = normalize(history.prevWorldNormal[nIdx]);
                const float relDepthDiff = std::abs(currD - prevD) / std::max(currD, minDepth);
                if (!(prevD > 0.0f) || relDepthDiff > temporalCfg.depthRejectRel ||
                    dot(currN, prevN) < temporalCfg.normalRejectDot) {
                    outStabilized[idx] = currV;
                    continue;
                }

                const float h00 = history.prevShadow[static_cast<size_t>(y0) * w + static_cast<size_t>(x0)];
                const float h10 = history.prevShadow[static_cast<size_t>(y0) * w + static_cast<size_t>(x1)];
                const float h01 = history.prevShadow[static_cast<size_t>(y1) * w + static_cast<size_t>(x0)];
                const float h11 = history.prevShadow[static_cast<size_t>(y1) * w + static_cast<size_t>(x1)];
                const float histV = (h00 * (1.0f - tx) + h10 * tx) * (1.0f - ty) +
                                    (h01 * (1.0f - tx) + h11 * tx) * ty;

                // 3x3 current neighborhood clamp prevents ghosting
                float nMin = currV;
                float nMax = currV;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t cy = std::clamp(static_cast<int32_t>(y) + dy, 0, static_cast<int32_t>(h) - 1);
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t cx = std::clamp(static_cast<int32_t>(x) + dx, 0, static_cast<int32_t>(w) - 1);
                        const float nv = currentShadow[static_cast<size_t>(cy) * w + static_cast<size_t>(cx)];
                        nMin = std::min(nMin, nv);
                        nMax = std::max(nMax, nv);
                    }
                }
                const float clampedHist = std::clamp(histV,
                                                     std::max(0.0f, nMin - temporalCfg.neighborhoodClamp),
                                                     std::min(1.0f, nMax + temporalCfg.neighborhoodClamp));
                const float alpha = std::clamp(temporalCfg.historyWeight, 0.0f, 0.98f);
                outStabilized[idx] = currV * (1.0f - alpha) + clampedHist * alpha;
            }
        }
    }, 16u);
}

Status CpuNsmSession::evaluate(const GBufferView& gbuf,
                               const LightDesc& light,
                               std::span<const CpuShadowPyramid> cascadePyramids,
                               std::span<float> outVisibility,
                               const TemporalHistoryView* history,
                               Backend* overrideBackend,
                               bool useEmaWeights,
                               cynnl::CpuPrecisionMode precision) const {
    if (auto st = validateLightDesc(light); !st.ok()) {
        return st;
    }
    const size_t nPix = static_cast<size_t>(gbuf.width) * gbuf.height;
    if (nPix == 0u || outVisibility.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "CpuNsmSession::evaluate: invalid GBuffer/output size");
    }
    if (cascadePyramids.size() < light.cascadeCount) {
        return Status::error(StatusCode::InvalidArgument, "CpuNsmSession::evaluate: missing cascade pyramids");
    }

    const Backend activeBackend = overrideBackend ? *overrideBackend : config_.backend;
    std::vector<float> rawShadow(nPix, 1.0f);

    if (activeBackend == Backend::Neural) {
        std::vector<float> features(nPix * kFeatureDim, 0.0f);
        std::vector<uint8_t> validMask(nPix, 0u);
        std::vector<float> adaptiveVis(nPix, 1.0f);
        if (auto st = extractFrameFeatures(gbuf, light, cascadePyramids, features, validMask, adaptiveVis); !st.ok()) {
            return st;
        }

        const uint32_t outDim = network_.outputDim();
        std::vector<float> netOut(nPix * outDim, 1.0f);
        if (auto st = network_.tryInfer(features, netOut, static_cast<uint32_t>(nPix), useEmaWeights, precision, 0u);
            !st.ok()) {
            return st;
        }

        for (size_t i = 0; i < nPix; ++i) {
            // As on the GPU: the sky is lit, then what the light cannot reach is dark, in a cascade or not
            if (!(gbuf.linearDepth[i] > 0.0f && std::isfinite(gbuf.linearDepth[i]))) {
                rawShadow[i] = 1.0f;
                continue;
            }
            const Vec3 norm = normalize(gbuf.worldNormal[i]);
            const Vec3 toLight = computeDirectionToLight(light, gbuf.worldPos[i]);
            if (dot(norm, toLight) <= 0.0f || !insideSpotCone(light, gbuf.worldPos[i])) {
                rawShadow[i] = 0.0f;
                continue;
            }
            if (validMask[i] == 0u) {
                rawShadow[i] = 1.0f;
                continue;
            }
            if (config_.outputMode == OutputMode::DirectVisibility) {
                rawShadow[i] = std::clamp(netOut[i], 0.0f, 1.0f);
            } else {
                rawShadow[i] = combineHybridVisibility(
                    netOut[i * 3u + 0u], netOut[i * 3u + 1u], netOut[i * 3u + 2u], adaptiveVis[i]);
            }
        }
    } else {
        cynnl::parallelFor(gbuf.height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                for (uint32_t x = 0u; x < gbuf.width; ++x) {
                    const size_t idx = static_cast<size_t>(y) * gbuf.width + x;
                    const float linDepth = gbuf.linearDepth[idx];
                    if (!(linDepth > 0.0f && std::isfinite(linDepth))) {
                        rawShadow[idx] = 1.0f;
                        continue;
                    }
                    const Vec3 pos = gbuf.worldPos[idx];
                    const Vec3 norm = normalize(gbuf.worldNormal[idx]);
                    const Vec3 toLight = computeDirectionToLight(light, pos);
                    const float ndotl = dot(norm, toLight);
                    if (ndotl <= 0.0f || !insideSpotCone(light, pos)) {
                        rawShadow[idx] = 0.0f;
                        continue;
                    }

                    auto evalOne = [&](const ShadowProjection& p) noexcept -> float {
                        const CpuShadowPyramid& pyramid = cascadePyramids[p.cascadeIndex];
                        switch (activeBackend) {
                        case Backend::HardShadowMap:
                            return evaluateHardShadowMap(p, pyramid, ndotl);
                        case Backend::Pcf16:
                            return evaluatePcf16(p, pyramid, ndotl, x, y);
                        case Backend::AnalyticalPcss:
                        default:
                            return evaluateAnalyticalPcss(p, pyramid, ndotl, x, y);
                        }
                    };

                    const CascadeLookup cascades = projectToCascades(light, linDepth, pos);
                    float v = evalOne(cascades.primary);
                    if (cascades.blendFactor > 0.0f) {
                        v = v * (1.0f - cascades.blendFactor) + evalOne(cascades.secondary) * cascades.blendFactor;
                    }
                    rawShadow[idx] = v;
                }
            }
        }, 16u);
    }

    if (history != nullptr && config_.temporal.enabled && history->valid) {
        applyTemporalStabilization(gbuf, rawShadow, *history, config_.temporal, outVisibility, light.unitsPerMeter);
    } else {
        std::copy_n(rawShadow.data(), nPix, outVisibility.data());
    }
    return Status::success();
}

} // namespace cynsm
