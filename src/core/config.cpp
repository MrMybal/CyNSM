// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/config.hpp"

#include <cmath>
#include <string>

namespace cynsm {

void applyPresetDefaults(NsmConfig& cfg) noexcept {
    switch (cfg.preset) {
    case Preset::Tiny:
        cfg.hiddenWidth = 16u;
        cfg.hiddenLayers = 2u;
        break;
    case Preset::Balanced:
        cfg.hiddenWidth = 32u;
        cfg.hiddenLayers = 2u;
        break;
    case Preset::Ultra:
        cfg.hiddenWidth = 48u;
        cfg.hiddenLayers = 3u;
        break;
    case Preset::Custom:
        break;
    }
}

cynnl::NetworkConfig makeNetworkConfig(const NsmConfig& cfg) {
    NsmConfig resolved = cfg;
    applyPresetDefaults(resolved);

    cynnl::NetworkConfig net{};
    net.encoding = cynnl::EncodingConfig::makeIdentity(kFeatureDim);

    net.mlp.hiddenWidth = resolved.hiddenWidth;
    net.mlp.hiddenLayers = resolved.hiddenLayers;
    net.mlp.outputDim = (resolved.outputMode == OutputMode::HybridFilter) ? 3u : 1u;
    net.mlp.hiddenActivation = cynnl::Activation::LeakyReLU;
    net.mlp.leakyReluAlpha = 0.05f;
    net.mlp.outputActivation = cynnl::Activation::Sigmoid;
    net.mlp.useBias = true;
    net.mlp.outputLayerInitScale = 0.5f;

    // CyNNL 0.4.0 Split Forward / Backward: host supplies exact dL/dOutput!
    net.loss = cynnl::LossType::External;

    net.optimizer.type = cynnl::OptimizerType::Adam;
    net.optimizer.learningRate = resolved.learningRate;
    net.optimizer.encodingLearningRate = resolved.learningRate;
    net.optimizer.beta1 = 0.9f;
    net.optimizer.beta2 = 0.99f;
    net.optimizer.epsilon = 1e-8f;
    net.optimizer.weightDecay = resolved.weightDecay;
    net.optimizer.lossScale = 256.0f;
    net.optimizer.dynamicLossScale = false;

    net.ema.enabled = resolved.enableEma;
    net.ema.decay = resolved.emaDecay;
    net.ema.biasCorrectedWarmup = true;

    net.qat.enabled = resolved.enableQat;
    net.qat.quantizeHiddenActivations = false;

    net.networkCount = 1u;
    net.seed = resolved.seed;
    return net;
}

Status validateLossConfig(const LossConfig& loss) {
    auto finiteNonNeg = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    if (!finiteNonNeg(loss.bceWeight) || !finiteNonNeg(loss.charbonnierWeight) ||
        !finiteNonNeg(loss.spatialGradWeight) || !finiteNonNeg(loss.penumbraBoost) ||
        !finiteNonNeg(loss.contactEdgeBoost)) {
        return Status::error(StatusCode::InvalidArgument, "LossConfig weights must be finite and >= 0");
    }
    if (!(loss.bceEpsilon > 0.0f && loss.bceEpsilon < 0.25f)) {
        return Status::error(StatusCode::InvalidArgument, "LossConfig::bceEpsilon must be in (0, 0.25)");
    }
    if (!(loss.charbonnierEps > 0.0f && std::isfinite(loss.charbonnierEps)) ||
        !(loss.spatialGradEps > 0.0f && std::isfinite(loss.spatialGradEps))) {
        return Status::error(StatusCode::InvalidArgument, "LossConfig epsilons must be finite and > 0");
    }
    return Status::success();
}

Status validateConfig(const NsmConfig& cfg) {
    if (auto st = validateLossConfig(cfg.loss); !st.ok()) {
        return st;
    }
    if (cfg.preset > Preset::Custom) {
        return Status::error(StatusCode::InvalidArgument, "Invalid NsmConfig::preset");
    }
    if (cfg.outputMode != OutputMode::DirectVisibility && cfg.outputMode != OutputMode::HybridFilter) {
        return Status::error(StatusCode::InvalidArgument, "Invalid NsmConfig::outputMode");
    }
    if (cfg.backend > Backend::HardShadowMap) {
        return Status::error(StatusCode::InvalidArgument, "Invalid NsmConfig::backend");
    }
    if (!(cfg.learningRate > 0.0f && std::isfinite(cfg.learningRate))) {
        return Status::error(StatusCode::InvalidArgument, "NsmConfig::learningRate must be finite and > 0");
    }
    if (cfg.enableEma && !(cfg.emaDecay >= 0.0f && cfg.emaDecay < 1.0f)) {
        return Status::error(StatusCode::InvalidArgument, "NsmConfig::emaDecay must be in [0, 1)");
    }
    const auto netCfg = makeNetworkConfig(cfg);
    return cynnl::validateNetworkConfig(netCfg);
}

Status validateLightDesc(const LightDesc& light) {
    if (light.cascadeCount == 0u || light.cascadeCount > kMaxCascades) {
        return Status::error(StatusCode::InvalidArgument, "LightDesc::cascadeCount must be in [1, 4]");
    }
    if (light.type == LightType::SpotPerspective && light.cascadeCount != 1u) {
        return Status::error(StatusCode::InvalidArgument, "SpotPerspective light must have cascadeCount == 1");
    }
    if (!(light.lightAngularRadius >= 0.0f && std::isfinite(light.lightAngularRadius))) {
        return Status::error(StatusCode::InvalidArgument, "LightDesc::lightAngularRadius must be finite and >= 0");
    }
    if (!(light.cascadeBlendFraction >= 0.0f && light.cascadeBlendFraction <= 0.5f)) {
        return Status::error(StatusCode::InvalidArgument, "LightDesc::cascadeBlendFraction must be in [0, 0.5]");
    }
    if (light.type == LightType::SpotPerspective && !(light.spotOuterCos >= -1.0f && light.spotOuterCos < 1.0f)) {
        return Status::error(StatusCode::InvalidArgument, "LightDesc::spotOuterCos must be in [-1, 1)");
    }
    if (!(light.unitsPerMeter > 0.0f && std::isfinite(light.unitsPerMeter))) {
        return Status::error(StatusCode::InvalidArgument, "LightDesc::unitsPerMeter must be finite and > 0");
    }
    for (uint32_t i = 0u; i < light.cascadeCount; ++i) {
        const auto& c = light.cascades[i];
        if (c.width == 0u || c.height == 0u) {
            return Status::error(StatusCode::InvalidArgument, "Cascade shadow map width/height must be > 0");
        }
        if (!(c.depthRange > 0.0f && std::isfinite(c.depthRange)) ||
            !(c.texelWorldSize > 0.0f && std::isfinite(c.texelWorldSize))) {
            return Status::error(StatusCode::InvalidArgument, "Cascade depthRange and texelWorldSize must be > 0");
        }
        if (!std::isfinite(c.uvMinX) || !std::isfinite(c.uvMinY) || !std::isfinite(c.uvScaleX) || !std::isfinite(c.uvScaleY)) {
            return Status::error(StatusCode::InvalidArgument, "Cascade atlas rect must be finite");
        }
        if (light.type == LightType::SpotPerspective && !(c.zNear > 0.0f && c.zFar > c.zNear)) {
            return Status::error(StatusCode::InvalidArgument, "SpotPerspective cascade requires 0 < zNear < zFar");
        }
    }
    return Status::success();
}

} // namespace cynsm
