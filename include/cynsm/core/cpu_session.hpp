// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"
#include "cynsm/core/format.hpp"
#include "cynsm/core/pyramid.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <span>

namespace cynsm {

// Input G-Buffer for one rendered frame (row-major width x height).
struct GBufferView {
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::span<const Vec3> worldPos;       // width * height, in the units of LightDesc
    std::span<const Vec3> worldNormal;    // width * height (unit length)
    std::span<const float> linearDepth;   // width * height, same units (<= 0 or non-finite => sky/invalid)
    std::span<const Vec2> motionVectors;  // Optional: pixel delta (prevX - currX, prevY - currY) in UV [0,1]
};

struct TemporalHistoryView {
    std::span<const float> prevShadow;      // width * height
    std::span<const float> prevLinearDepth; // width * height
    std::span<const Vec3> prevWorldNormal;  // width * height
    bool valid = false;
};

// CPU Reference Session: supports Neural (via CyNNL 0.4.0 CpuNetwork), AnalyticalPcss,
// Pcf16, HardShadowMap, Multi-Cascade CSM (1..4) with smooth blending, SpotPerspective,
// and optional lightweight temporal stabilization.
class CpuNsmSession {
public:
    CpuNsmSession() = default;

    [[nodiscard]] static Result<CpuNsmSession> create(const NsmConfig& cfg);
    [[nodiscard]] static Result<CpuNsmSession> fromModel(CynsmModel model);
    [[nodiscard]] static Result<CpuNsmSession> load(const std::filesystem::path& path);

    // Evaluates shadow visibility [0, 1] for all pixels of `gbuf`, writing into `outVisibility`.
    // `cascadePyramids` must have `light.cascadeCount` valid CpuShadowPyramids.
    [[nodiscard]] Status evaluate(const GBufferView& gbuf,
                                  const LightDesc& light,
                                  std::span<const CpuShadowPyramid> cascadePyramids,
                                  std::span<float> outVisibility,
                                  const TemporalHistoryView* history = nullptr,
                                  Backend* overrideBackend = nullptr,
                                  bool useEmaWeights = true,
                                  cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32) const;

    // Extracts the raw 32-float feature buffer [W*H*32] + validMask [W*H] + adaptiveVis [W*H]
    // for training or parity tests (supports CSM smooth cascade blending).
    [[nodiscard]] Status extractFrameFeatures(const GBufferView& gbuf,
                                              const LightDesc& light,
                                              std::span<const CpuShadowPyramid> cascadePyramids,
                                              std::span<float> outFeatures,
                                              std::span<uint8_t> outValidMask,
                                              std::span<float> outAdaptiveVis) const;

    // Standalone lightweight temporal stabilization pass (motion vectors + depth/normal rejection).
    // unitsPerMeter: unit of the depths of `gbuf` and `history`, see LightDesc.
    static void applyTemporalStabilization(const GBufferView& gbuf,
                                           std::span<const float> currentShadow,
                                           const TemporalHistoryView& history,
                                           const TemporalConfig& temporalCfg,
                                           std::span<float> outStabilized,
                                           float unitsPerMeter = 1.0f);

    [[nodiscard]] const NsmConfig& config() const noexcept { return config_; }
    [[nodiscard]] NsmConfig& config() noexcept { return config_; }
    [[nodiscard]] const FeatureNormalization& normalization() const noexcept { return norm_; }
    [[nodiscard]] FeatureNormalization& normalization() noexcept { return norm_; }
    [[nodiscard]] const CynsmMetadata& metadata() const noexcept { return metadata_; }
    [[nodiscard]] CynsmMetadata& metadata() noexcept { return metadata_; }

    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept { return network_; }
    [[nodiscard]] cynnl::CpuNetwork& network() noexcept { return network_; }

    [[nodiscard]] Status save(const std::filesystem::path& path,
                              cynnl::SaveFlags flags = cynnl::SaveFlags::Default) const;

private:
    NsmConfig config_{};
    CynsmMetadata metadata_{};
    FeatureNormalization norm_{};
    cynnl::CpuNetwork network_;
};

} // namespace cynsm
