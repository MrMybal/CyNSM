// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/train/trainer.hpp"
#include "cynnl/vk/context.hpp"

#include <functional>
#include <span>

namespace cynsm::train {

// GPU Vulkan 1.3/1.4 trainer using CyNNL 0.4.0 Split Forward / Backward
// (recordTrainForward -> nsm_loss_grad.slang -> recordTrainBackward).
[[nodiscard]] Result<TrainResult> trainModelGpu(
    const TrainConfig& trainCfg,
    std::span<const TrainingViewSample> trainViews,
    const RenderedFrame* validationFrame = nullptr,
    const std::function<void(const TrainProgress&)>& onProgress = nullptr);

// Same GPU training pipeline on a caller-supplied non-owning VkContext + VkQueue + VkCommandPool.
[[nodiscard]] Result<TrainResult> trainModelGpuOnContext(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const TrainConfig& trainCfg,
    std::span<const TrainingViewSample> trainViews,
    const RenderedFrame* validationFrame = nullptr,
    const std::function<void(const TrainProgress&)>& onProgress = nullptr);

} // namespace cynsm::train
