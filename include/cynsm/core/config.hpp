// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/types.hpp"
#include "cynnl/core/config.hpp"

#include <array>
#include <cstdint>

namespace cynsm {

// Describes one cascade (Directional CSM) or the single frustum (SpotPerspective).
// Layout matches CynsmCascadeDesc in shaders/public/cynsm.slang (112 bytes, scalar layout).
struct CascadeDesc {
    Mat4 worldToLightClip{};     // Maps world pos -> clip (ndc.xy in [-1,1], ndc.z in [0,1])
    float splitNear = 0.1f;      // View-space linear depth start of cascade
    float splitFar = 100.0f;     // View-space linear depth end of cascade
    float texelWorldSize = 0.02f;// Approximate world size of a shadow map texel (at mid-depth for spot)
    float depthRange = 50.0f;    // World depth range (zFar - zNear) of light frustum
    float zNear = 0.1f;          // Light frustum near plane (used to linearize perspective depth)
    float zFar = 50.0f;          // Light frustum far plane
    uint32_t width = 512u;       // Shadow map resolution X
    uint32_t height = 512u;      // Shadow map resolution Y
    // Sub-rect in atlas (0..1); default full texture. No filter reads outside of it. Align tiles to 16
    // texels: a texel of the coarsest pyramid level covers 16 x 16 of them, and mixes tiles otherwise.
    float uvMinX = 0.0f;
    float uvMinY = 0.0f;
    float uvScaleX = 1.0f;
    float uvScaleY = 1.0f;
};
static_assert(sizeof(CascadeDesc) == 112, "CascadeDesc must match CynsmCascadeDesc (112 bytes)");

// Physical light + CSM / Spot configuration. Distances are in the host's units, see unitsPerMeter.
// Matches CynsmLightDesc in shaders/public/cynsm.slang.
struct LightDesc {
    LightType type = LightType::DirectionalCsm;
    uint32_t cascadeCount = 1u;        // 1..4 for DirectionalCsm, 1 for SpotPerspective
    float lightAngularRadius = 0.035f; // Half-angle in radians (directional) or effective angular radius
    float lightWorldRadius = 0.25f;    // Physical disk radius (SpotPerspective)
    Vec3 directionToLight{0.4f, 0.8f, 0.45f}; // Unit vector from surface toward light (Directional)
    float cascadeBlendFraction = 0.12f;// Smooth transition band at cascade boundaries (0..0.35)
    Vec3 worldPosition{0.0f, 10.0f, 0.0f};    // Light world position (SpotPerspective)
    float spotOuterCos = 0.0f;         // Cosine of outer cone half-angle (SpotPerspective): dark outside.
                                       // 0 = no cone, the light fills the frustum of its shadow map
    std::array<CascadeDesc, kMaxCascades> cascades{};
    // Units of the host's world in one meter: 1 = meters, 100 = centimeters. Every distance the host
    // gives is in its own units: this light and its cascades, the positions and depths of the G-buffer.
    float unitsPerMeter = 1.0f;
};

// Optional per-feature standardization stored in .cynsm and mirrored to GPU.
struct FeatureNormalization {
    std::array<float, kFeatureDim> mean{};
    std::array<float, kFeatureDim> invStd{};
    uint32_t enabled = 0u;
    uint32_t reserved[3] = {};

    FeatureNormalization() noexcept {
        mean.fill(0.0f);
        invStd.fill(1.0f);
    }
};
static_assert(sizeof(FeatureNormalization) == 272, "FeatureNormalization must be 272 bytes");

struct LossConfig {
    float bceWeight = 0.35f;          // Binary cross-entropy weight
    float charbonnierWeight = 1.0f;   // Charbonnier L1 weight
    float spatialGradWeight = 0.45f;  // Spatial edge / penumbra smoothness gradient weight
    float penumbraBoost = 2.0f;       // Extra weight on penumbra transition pixels 4*t*(1-t)
    float contactEdgeBoost = 2.5f;    // Extra weight on sharp GT shadow boundaries |grad(t)|
    float bceEpsilon = 1e-4f;         // Clamp for numerical stability in BCE
    float charbonnierEps = 1e-3f;     // Smoothness epsilon for Charbonnier L1
    float spatialGradEps = 1e-3f;     // Smoothness epsilon for spatial gradient Charbonnier
};

struct TemporalConfig {
    bool enabled = false;
    float historyWeight = 0.85f;       // Max EMA blend factor when pixel passes disocclusion checks
    float depthRejectRel = 0.03f;      // Relative linear depth difference threshold
    float normalRejectDot = 0.90f;     // Min dot(currNormal, prevNormal) to accept history
    float neighborhoodClamp = 0.15f;   // Variance/min-max slack around current 3x3 neighborhood
};

struct NsmConfig {
    Preset preset = Preset::Balanced;
    OutputMode outputMode = OutputMode::DirectVisibility;
    Backend backend = Backend::Neural;

    // Custom MLP dimensions (used only when preset == Preset::Custom; filled automatically otherwise)
    uint32_t hiddenWidth = 32u;
    uint32_t hiddenLayers = 2u;

    // Training hyperparameters
    float learningRate = 3e-3f;
    float weightDecay = 1e-5f;
    bool enableEma = true;
    float emaDecay = 0.985f;
    bool enableQat = false;
    uint64_t seed = 42ull;

    LossConfig loss{};
    TemporalConfig temporal{};
};

// Populates hiddenWidth/hiddenLayers for Tiny (2x16), Balanced (2x32), Ultra (3x48).
void applyPresetDefaults(NsmConfig& cfg) noexcept;

// Builds a CyNNL 0.4.0 NetworkConfig (Identity(32) + LeakyReLU MLP + Sigmoid output + LossType::External).
[[nodiscard]] cynnl::NetworkConfig makeNetworkConfig(const NsmConfig& cfg);

[[nodiscard]] Status validateConfig(const NsmConfig& cfg);
[[nodiscard]] Status validateLightDesc(const LightDesc& light);
[[nodiscard]] Status validateLossConfig(const LossConfig& loss);

} // namespace cynsm
