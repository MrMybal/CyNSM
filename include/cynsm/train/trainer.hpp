// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"
#include "cynsm/core/cpu_session.hpp"
#include "cynsm/core/format.hpp"
#include "cynsm/core/test_scene.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cynsm::train {

enum class TrainBackend : uint32_t {
    Auto = 0, // GPU Vulkan if available, else CPU
    Cpu = 1,  // Pure C++20 CPU (CyNNL CpuNetwork::trainStepFromOutputGrad)
    Gpu = 2   // Vulkan 1.3/1.4 Split Forward/Backward (CyNNL VkNetwork + nsm_loss_grad.slang)
};

struct TrainingViewSample {
    uint32_t width = 0u;
    uint32_t height = 0u;
    Vector<float> features;     // width * height * kFeatureDim
    Vector<float> targetVis;    // width * height (ray-traced area-light GT)
    Vector<float> adaptiveVis;  // width * height (feature[30], for HybridFilter)
    Vector<uint8_t> validMask;  // width * height
};

struct DatasetConfig {
    uint32_t viewCount = 8u;
    uint32_t width = 128u;
    uint32_t height = 96u;
    uint32_t rayTracedSpp = 128u;
    bool varyShadowMapRes = true;    // Cycles 256, 512, 1024
    bool varyLightRadius = true;     // Cycles 0.015 .. 0.075 rad
    bool includeSpotViews = true;    // Includes perspective spot shadow maps
    uint64_t seed = 2026ull;
};

struct TrainConfig {
    NsmConfig nsm{};
    TrainBackend backend = TrainBackend::Auto;
    uint32_t steps = 400u;
    uint32_t evalEvery = 50u;
    float lrMinRatio = 0.05f;        // Cosine decay floor relative to nsm.learningRate
    bool computeFeatureNorm = false; // Features are already bounded [-1, 1]; optional z-score norm
    bool verbose = false;
    std::string vkDeviceFilter;      // Optional GPU substring filter (e.g., "RTX", "AMD")
};

struct TrainProgress {
    uint32_t step = 0u;
    uint32_t totalSteps = 0u;
    double loss = 0.0;
    double valPsnrDb = 0.0;
    double valMae = 0.0;
};

struct TrainResult {
    CynsmModel model;
    TrainBackend usedBackend = TrainBackend::Cpu;
    std::string deviceName;
    double initialLoss = 0.0;
    double finalLoss = 0.0;
    QualityMetrics valMetrics{};
    double elapsedSeconds = 0.0;
};

// Generates a multi-view, multi-resolution, multi-light-radius training dataset from ShadowTestScene.
[[nodiscard]] std::vector<TrainingViewSample> buildTrainingDataset(const DatasetConfig& cfg);

// Trains a CyNSM model end-to-end on CPU or GPU using CyNNL 0.4.0 Split Forward / Backward.
[[nodiscard]] Result<TrainResult> trainModel(
    const TrainConfig& trainCfg,
    std::span<const TrainingViewSample> trainViews,
    const RenderedFrame* validationFrame = nullptr,
    const std::function<void(const TrainProgress&)>& onProgress = nullptr);

} // namespace cynsm::train
