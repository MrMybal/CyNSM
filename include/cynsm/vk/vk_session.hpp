// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"
#include "cynsm/core/format.hpp"
#include "cynsm/vk/shader_source.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace cynsm::vk {

enum class VkInferMode : uint32_t {
    Auto = 0,            // Fastest supported path (InlineCoopVec -> BatchCoopMat -> InlineFp16)
    InlineFp16 = 1,      // Single-pass cynnlEvalInline (CynnlInlineBuffers, FP16)
    InlineCoopVec = 2,   // Single-pass cynnlEvalInline (cynnl_inline_eval_coopvec, CoopVec)
    InlineBdaFp16 = 3,   // Single-pass cynnlEvalInline (CynnlInlineAddresses BDA, FP16)
    InlineBdaCoopVec = 4,// Single-pass cynnlEvalInline (CynnlInlineAddresses BDA, CoopVec)
    InlineDp4a = 5,      // Single-pass cynnlEvalInlineDp4a (INT8 DP4a)
    BatchCoopMat = 6,    // Extract features -> VkNetwork::recordInfer (CoopMat) -> finalize
    BatchFp16 = 7        // Extract features -> VkNetwork::recordInfer (FP16) -> finalize
};

[[nodiscard]] constexpr const char* vkInferModeName(VkInferMode mode) noexcept {
    switch (mode) {
    case VkInferMode::Auto:             return "auto";
    case VkInferMode::InlineFp16:       return "inline-fp16";
    case VkInferMode::InlineCoopVec:    return "inline-coopvec";
    case VkInferMode::InlineBdaFp16:    return "inline-bda-fp16";
    case VkInferMode::InlineBdaCoopVec: return "inline-bda-coopvec";
    case VkInferMode::InlineDp4a:       return "inline-dp4a";
    case VkInferMode::BatchCoopMat:     return "batch-coopmat";
    case VkInferMode::BatchFp16:        return "batch-fp16";
    }
    return "unknown";
}

// Lightweight RAII 2D / 2D-Array image allocated on an externally owned VkDevice.
class VkImageResource {
public:
    VkImageResource() = default;
    ~VkImageResource();
    VkImageResource(const VkImageResource&) = delete;
    VkImageResource& operator=(const VkImageResource&) = delete;
    VkImageResource(VkImageResource&& other) noexcept;
    VkImageResource& operator=(VkImageResource&& other) noexcept;

    static Result<VkImageResource> create(const cynnl::vk::VkContext& ctx,
                                          uint32_t width,
                                          uint32_t height,
                                          VkFormat format,
                                          VkImageUsageFlags usage,
                                          uint32_t mipLevels = 1u,
                                          uint32_t arrayLayers = 1u,
                                          bool forceArrayView = false);

    void destroy() noexcept;

    [[nodiscard]] bool valid() const noexcept { return image_ != VK_NULL_HANDLE; }
    [[nodiscard]] VkImage image() const noexcept { return image_; }
    [[nodiscard]] VkImageView fullView() const noexcept { return fullView_; }
    [[nodiscard]] VkImageView mipView(uint32_t mip) const noexcept;
    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }
    [[nodiscard]] uint32_t mipLevels() const noexcept { return mipLevels_; }
    [[nodiscard]] uint32_t arrayLayers() const noexcept { return arrayLayers_; }
    [[nodiscard]] VkFormat format() const noexcept { return format_; }

    // Records a Synchronization2 layout transition over all mips and layers (or a single mip).
    void recordTransition(VkCommandBuffer cmd,
                          VkImageLayout oldLayout,
                          VkImageLayout newLayout,
                          VkPipelineStageFlags2 srcStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          VkAccessFlags2 srcAccess = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
                          VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          VkAccessFlags2 dstAccess = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
                          uint32_t baseMip = 0u,
                          uint32_t mipCount = VK_REMAINING_MIP_LEVELS) const noexcept;

private:
    cynnl::vk::VkContext ctx_{};
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkImageView fullView_ = VK_NULL_HANDLE;
    std::array<VkImageView, kPyramidLevels> mipViews_{};
    uint32_t width_ = 0u;
    uint32_t height_ = 0u;
    uint32_t mipLevels_ = 1u;
    uint32_t arrayLayers_ = 1u;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    uint64_t memoryBytes_ = 0u;
};

struct VkNsmSessionCreateInfo {
    NsmConfig config{};
    uint32_t maxWidth = 2560u;
    uint32_t maxHeight = 1440u;
    VkInferMode inferMode = VkInferMode::Auto;
    cynnl::ExecutionBackend networkInferBackend = cynnl::ExecutionBackend::Auto;
    bool enableBdaInline = true;       // Enables CynnlInlineAddresses when device supports BDA + int64
    bool enableImageInference = false; // Enables VkNetwork::recordInferImages support
    uint32_t maxFramesInFlight = 3u;
    const IShaderBinarySource* shaderSource = nullptr; // Optional external SPIR-V source (CYNSM_EMBED_SPIRV=OFF)
};

// Views passed to recordEvaluate() — images must be in their specified layouts.
struct VkEvaluateInputs {
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t shadowMapWidth = 0u;
    uint32_t shadowMapHeight = 0u;
    VkImageView worldPosDepthView = VK_NULL_HANDLE;  // RGBA32F (xyz=worldPos, w=linearDepth, in the units of LightDesc)
    VkImageLayout worldPosDepthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageView worldNormalView = VK_NULL_HANDLE;    // RGBA32F/RGBA16F (xyz=worldNormal)
    VkImageLayout worldNormalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageView pyramidArrayView = VK_NULL_HANDLE;   // RGBA32F 2D-Array (5 mips, cascadeCount layers)
    VkImageLayout pyramidLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageView outputShadowView = VK_NULL_HANDLE;   // R32F storage image
    VkImageLayout outputShadowLayout = VK_IMAGE_LAYOUT_GENERAL;
    Backend* overrideBackend = nullptr;
    VkInferMode* overrideInferMode = nullptr;
    bool useEmaWeights = true;
};

struct VkTemporalInputs {
    uint32_t width = 0u;
    uint32_t height = 0u;
    VkImageView currShadowView = VK_NULL_HANDLE;
    VkImageView prevShadowView = VK_NULL_HANDLE;
    VkImageView currPosDepthView = VK_NULL_HANDLE;
    VkImageView prevPosDepthView = VK_NULL_HANDLE;
    VkImageView currNormalView = VK_NULL_HANDLE;
    VkImageView prevNormalView = VK_NULL_HANDLE;
    VkImageView motionVectorsView = VK_NULL_HANDLE;
    VkImageView outShadowView = VK_NULL_HANDLE;
    VkImageLayout sampledLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageLayout outLayout = VK_IMAGE_LAYOUT_GENERAL;
};

// Non-owning Vulkan 1.3/1.4 CyNSM runtime session.
// Never creates or destroys VkInstance, VkDevice, or VkQueue.
class VkNsmSession {
public:
    VkNsmSession();
    ~VkNsmSession();
    VkNsmSession(const VkNsmSession&) = delete;
    VkNsmSession& operator=(const VkNsmSession&) = delete;
    VkNsmSession(VkNsmSession&&) noexcept;
    VkNsmSession& operator=(VkNsmSession&&) noexcept;

    static Result<VkNsmSession> create(const cynnl::vk::VkContext& ctx,
                                       const VkNsmSessionCreateInfo& info);

    // Starts recording a frame. The host has waited for the frame it last recorded with this slot
    // (frame index % maxFramesInFlight): what the session keeps for that frame, its lights among others,
    // is reused. A host that never calls it must not have more than 64 lights per slot in flight.
    void beginFrame(uint32_t frameSlot) noexcept;

    // Synchronous weight & normalization upload from a CpuNetwork / CynsmModel.
    Status uploadFromCpu(VkQueue queue, VkCommandPool cmdPool,
                         const cynnl::CpuNetwork& cpuNet,
                         const FeatureNormalization& norm);

    // Non-blocking command-buffer weight upload using CyNNL 0.4.0 StagingRange.
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    Status recordUploadFromCpu(VkCommandBuffer cmd,
                               const cynnl::CpuNetwork& cpuNet,
                               const FeatureNormalization& norm,
                               const cynnl::vk::StagingRange& staging);

    // Gives the light / CSM cascades the next recordEvaluate calls use, until the next call: a light
    // that does not change is given once. Passes already recorded keep theirs, so one session can
    // evaluate several lights in a frame: updateLightDesc(A), recordEvaluate, updateLightDesc(B), ...
    Status updateLightDesc(const LightDesc& light);

    // Records the 5-level Shadow Map Pyramid build (L0 init + L1..L4 2x2 min/mean/m2/max reductions).
    // Transitions pyramidImage from UNDEFINED/GENERAL to SHADER_READ_ONLY_OPTIMAL on exit.
    Status recordBuildPyramid(VkCommandBuffer cmd,
                              VkImageView shadowMapArrayView,
                              VkImageLayout shadowMapLayout,
                              const VkImageResource& pyramidImage,
                              uint32_t cascadeCount);

    // Records shadow reconstruction (Neural inline/batch or Analytical PCSS/PCF16/HardSM).
    // The buffers of the batch modes (about 140 bytes per pixel of maxWidth x maxHeight) are made by create()
    // when the session resolves to one of them, else here, by the first call that asks for one.
    Status recordEvaluate(VkCommandBuffer cmd, const VkEvaluateInputs& inputs);

    // Records optional motion-vector temporal stabilization pass. The depths are in the units of the
    // last light given (LightDesc::unitsPerMeter).
    Status recordTemporal(VkCommandBuffer cmd, const VkTemporalInputs& inputs);

    // Direct access to CyNNL 0.4.0 VkNetwork (for recordInferImages, inline descriptors, etc.)
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;
    [[nodiscard]] cynnl::vk::VkNetwork& network() noexcept;
    [[nodiscard]] const NsmConfig& config() const noexcept;
    [[nodiscard]] NsmConfig& config() noexcept;
    [[nodiscard]] VkInferMode resolvedInferMode() const noexcept;
    [[nodiscard]] bool supportsInferMode(VkInferMode mode) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynsm::vk
