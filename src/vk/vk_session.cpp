// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/vk/vk_session.hpp"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace cynsm::vk {

static_assert(sizeof(LightDesc) == 500, "LightDesc must match CynsmLightDesc (500 bytes, scalar layout)");

namespace {

std::span<const uint32_t> resolveProgram(const IShaderBinarySource* src, std::string_view name) {
    if (src != nullptr) {
        const auto external = src->spirv(name);
        if (!external.empty()) {
            return external;
        }
    }
    return embeddedSpirv(name);
}

Result<cynnl::vk::ComputeKernel> makeKernel(
    const cynnl::vk::VkContext& ctx,
    const IShaderBinarySource* src,
    std::string_view name,
    uint32_t storageBufs,
    uint32_t sampledImgs,
    uint32_t storageImgs,
    uint32_t pushBytes,
    std::span<const uint32_t> specialization = {}) {
    const auto spv = resolveProgram(src, name);
    if (spv.empty()) {
        return Status::error(StatusCode::Unsupported,
                             std::string("CyNSM: SPIR-V program not available: ") + std::string(name));
    }
    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = spv;
    kd.entryPoint = "main";
    kd.storageBufferCount = storageBufs;
    kd.sampledImageCount = sampledImgs;
    kd.storageImageCount = storageImgs;
    kd.pushConstantBytes = pushBytes;
    kd.allowPushDescriptors = true;
    kd.specializationConstants = specialization;
    return cynnl::vk::ComputeKernel::create(ctx, kd);
}

uint32_t divUp(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

// Hidden widths cynsmEvalCoopVec (nsm_eval_inline.slang) evaluates. CyNNL may accept others one day:
// a network of another width then keeps the FP16 path instead of being read with wrong dimensions.
constexpr std::array<uint32_t, 4> kCoopVecWidths{16u, 32u, 64u, 128u};

} // namespace

// ---------------------------------------------------------------------------
// VkImageResource
// ---------------------------------------------------------------------------
VkImageResource::~VkImageResource() {
    destroy();
}

VkImageResource::VkImageResource(VkImageResource&& other) noexcept
    : ctx_(std::move(other.ctx_)),
      image_(other.image_),
      memory_(other.memory_),
      fullView_(other.fullView_),
      mipViews_(other.mipViews_),
      width_(other.width_),
      height_(other.height_),
      mipLevels_(other.mipLevels_),
      arrayLayers_(other.arrayLayers_),
      format_(other.format_),
      memoryBytes_(other.memoryBytes_) {
    other.image_ = VK_NULL_HANDLE;
    other.memory_ = VK_NULL_HANDLE;
    other.fullView_ = VK_NULL_HANDLE;
    other.mipViews_.fill(VK_NULL_HANDLE);
    other.memoryBytes_ = 0u;
}

VkImageResource& VkImageResource::operator=(VkImageResource&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = std::move(other.ctx_);
        image_ = other.image_;
        memory_ = other.memory_;
        fullView_ = other.fullView_;
        mipViews_ = other.mipViews_;
        width_ = other.width_;
        height_ = other.height_;
        mipLevels_ = other.mipLevels_;
        arrayLayers_ = other.arrayLayers_;
        format_ = other.format_;
        memoryBytes_ = other.memoryBytes_;
        other.image_ = VK_NULL_HANDLE;
        other.memory_ = VK_NULL_HANDLE;
        other.fullView_ = VK_NULL_HANDLE;
        other.mipViews_.fill(VK_NULL_HANDLE);
        other.memoryBytes_ = 0u;
    }
    return *this;
}

void VkImageResource::destroy() noexcept {
    if (!ctx_.valid()) {
        return;
    }
    const auto& tbl = ctx_.table();
    const VkDevice dev = ctx_.device();
    const VkAllocationCallbacks* alloc = ctx_.allocationCallbacks();
    for (auto& v : mipViews_) {
        if (v != VK_NULL_HANDLE) {
            tbl.vkDestroyImageView(dev, v, alloc);
            v = VK_NULL_HANDLE;
        }
    }
    if (fullView_ != VK_NULL_HANDLE) {
        tbl.vkDestroyImageView(dev, fullView_, alloc);
        fullView_ = VK_NULL_HANDLE;
    }
    if (image_ != VK_NULL_HANDLE) {
        tbl.vkDestroyImage(dev, image_, alloc);
        image_ = VK_NULL_HANDLE;
    }
    if (memory_ != VK_NULL_HANDLE) {
        tbl.vkFreeMemory(dev, memory_, alloc);
        ctx_.noteDeviceMemoryFreed(memoryBytes_);
        memory_ = VK_NULL_HANDLE;
        memoryBytes_ = 0u;
    }
}

Result<VkImageResource> VkImageResource::create(const cynnl::vk::VkContext& ctx,
                                                uint32_t width,
                                                uint32_t height,
                                                VkFormat format,
                                                VkImageUsageFlags usage,
                                                uint32_t mipLevels,
                                                uint32_t arrayLayers,
                                                bool forceArrayView) {
    if (!ctx.valid() || width == 0u || height == 0u || mipLevels == 0u || mipLevels > kPyramidLevels ||
        arrayLayers == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkImageResource::create: invalid parameters");
    }

    VkImageResource res{};
    res.ctx_ = ctx;
    res.width_ = width;
    res.height_ = height;
    res.mipLevels_ = mipLevels;
    res.arrayLayers_ = arrayLayers;
    res.format_ = format;

    const auto& tbl = ctx.table();
    const VkDevice dev = ctx.device();
    const VkAllocationCallbacks* alloc = ctx.allocationCallbacks();

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1u};
    ici.mipLevels = mipLevels;
    ici.arrayLayers = arrayLayers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult vr = tbl.vkCreateImage(dev, &ici, alloc, &res.image_);
    if (vr != VK_SUCCESS) {
        return Status::deviceError(static_cast<int32_t>(vr), "VkImageResource: vkCreateImage failed");
    }

    VkMemoryRequirements memReq{};
    tbl.vkGetImageMemoryRequirements(dev, res.image_, &memReq);
    auto memTypeRes = ctx.findMemoryType(memReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!memTypeRes.ok()) {
        return memTypeRes.status();
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = memReq.size;
    mai.memoryTypeIndex = memTypeRes.value();
    vr = tbl.vkAllocateMemory(dev, &mai, alloc, &res.memory_);
    if (vr != VK_SUCCESS) {
        return Status::deviceError(static_cast<int32_t>(vr), "VkImageResource: vkAllocateMemory failed");
    }
    res.memoryBytes_ = memReq.size;
    ctx.noteDeviceMemoryAllocated(memReq.size);

    vr = tbl.vkBindImageMemory(dev, res.image_, res.memory_, 0u);
    if (vr != VK_SUCCESS) {
        return Status::deviceError(static_cast<int32_t>(vr), "VkImageResource: vkBindImageMemory failed");
    }

    const bool useArrayView = forceArrayView || (arrayLayers > 1u);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = res.image_;
    vci.viewType = useArrayView ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.baseMipLevel = 0u;
    vci.subresourceRange.levelCount = mipLevels;
    vci.subresourceRange.baseArrayLayer = 0u;
    vci.subresourceRange.layerCount = arrayLayers;

    vr = tbl.vkCreateImageView(dev, &vci, alloc, &res.fullView_);
    if (vr != VK_SUCCESS) {
        return Status::deviceError(static_cast<int32_t>(vr), "VkImageResource: vkCreateImageView (full) failed");
    }

    if (mipLevels > 1u || useArrayView) {
        for (uint32_t m = 0u; m < mipLevels; ++m) {
            VkImageViewCreateInfo mci = vci;
            mci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            mci.subresourceRange.baseMipLevel = m;
            mci.subresourceRange.levelCount = 1u;
            vr = tbl.vkCreateImageView(dev, &mci, alloc, &res.mipViews_[m]);
            if (vr != VK_SUCCESS) {
                return Status::deviceError(static_cast<int32_t>(vr),
                                           "VkImageResource: vkCreateImageView (mip) failed");
            }
        }
    }

    return res;
}

VkImageView VkImageResource::mipView(uint32_t mip) const noexcept {
    if (mip >= mipLevels_) {
        return VK_NULL_HANDLE;
    }
    return (mipViews_[mip] != VK_NULL_HANDLE) ? mipViews_[mip] : fullView_;
}

void VkImageResource::recordTransition(VkCommandBuffer cmd,
                                       VkImageLayout oldLayout,
                                       VkImageLayout newLayout,
                                       VkPipelineStageFlags2 srcStage,
                                       VkAccessFlags2 srcAccess,
                                       VkPipelineStageFlags2 dstStage,
                                       VkAccessFlags2 dstAccess,
                                       uint32_t baseMip,
                                       uint32_t mipCount) const noexcept {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image_;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = baseMip;
    barrier.subresourceRange.levelCount = (mipCount == VK_REMAINING_MIP_LEVELS) ? (mipLevels_ - baseMip) : mipCount;
    barrier.subresourceRange.baseArrayLayer = 0u;
    barrier.subresourceRange.layerCount = arrayLayers_;

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1u;
    dep.pImageMemoryBarriers = &barrier;
    ctx_.table().vkCmdPipelineBarrier2(cmd, &dep);
}

// ---------------------------------------------------------------------------
// VkNsmSession::Impl
// ---------------------------------------------------------------------------
struct VkNsmSession::Impl {
    cynnl::vk::VkContext ctx{};
    NsmConfig config{};
    uint32_t maxWidth = 0u;
    uint32_t maxHeight = 0u;
    VkInferMode resolvedMode = VkInferMode::InlineFp16;
    bool bdaEnabled = false;
    bool coopVecReady = false;
    bool dp4aReady = false;

    cynnl::vk::VkNetwork network;
    cynnl::vk::DescriptorArena arena;

    // The GPU reads a light when it runs, not when recordEvaluate is called: every light recorded in a
    // frame gets a region of its own, in blocks that belong to the slot of the frame.
    static constexpr VkDeviceSize kLightStride = 512u; // aligned for every device (the limit is <= 256)
    static constexpr uint32_t kLightsPerBlock = 16u;
    // A host that never calls beginFrame changes slot after this many lights, like the DescriptorArena
    static constexpr uint32_t kLightsPerImplicitFrame = 64u;
    static_assert(sizeof(LightDesc) <= kLightStride, "a region holds one LightDesc");
    struct LightSlot {
        std::vector<cynnl::vk::GpuBuffer> blocks;
        uint32_t used = 0u; // regions taken since beginFrame
    };
    LightDesc light{};         // as the host last gave it
    bool hasLight = false;
    bool lightWritten = false; // `lightRegion` holds `light`
    cynnl::vk::BufferSlice lightRegion{};
    std::vector<LightSlot> lightSlots;
    uint32_t lightSlot = 0u;
    bool explicitFrames = false;
    cynnl::vk::GpuBuffer normBuf;
    cynnl::vk::InlineEvalDescBuffer evalDescMaster;
    cynnl::vk::InlineEvalDescBuffer evalDescEma;
    cynnl::vk::GpuBuffer bdaAddrsMasterBuf;
    cynnl::vk::GpuBuffer bdaAddrsEmaBuf;

    // Buffers between the passes of the batch path (140 bytes per pixel: 277 MiB at 1080p), see
    // ensureBatchBuffers
    cynnl::vk::GpuBuffer batchFeaturesBuf;
    cynnl::vk::GpuBuffer batchAuxBuf;
    cynnl::vk::GpuBuffer batchNetOutBuf;

    // Compute kernels
    cynnl::vk::ComputeKernel kPyrInit;
    cynnl::vk::ComputeKernel kPyrDown;
    cynnl::vk::ComputeKernel kInlineFp16;
    cynnl::vk::ComputeKernel kInlineCoopVec;
    cynnl::vk::ComputeKernel kInlineBdaFp16;
    cynnl::vk::ComputeKernel kInlineBdaCoopVec;
    cynnl::vk::ComputeKernel kInlineDp4a;
    cynnl::vk::ComputeKernel kExtractFeat;
    cynnl::vk::ComputeKernel kFinalizeBatch;
    cynnl::vk::ComputeKernel kAnalytical;
    cynnl::vk::ComputeKernel kTemporal;

    Status refreshInlineMetadata() {
        if (auto st = evalDescMaster.update(network, false); !st.ok()) return st;
        if (auto st = evalDescEma.update(network, true); !st.ok()) return st;
        if (bdaEnabled) {
            auto aM = cynnl::vk::inlineInferAddresses(network, false);
            if (!aM.ok()) return aM.status();
            auto aE = cynnl::vk::inlineInferAddresses(network, true);
            if (!aE.ok()) return aE.status();
            if (auto st = bdaAddrsMasterBuf.uploadHost(&aM.value(), sizeof(cynnl::vk::InlineInferAddresses)); !st.ok()) {
                return st;
            }
            if (auto st = bdaAddrsEmaBuf.uploadHost(&aE.value(), sizeof(cynnl::vk::InlineInferAddresses)); !st.ok()) {
                return st;
            }
        }
        return Status::success();
    }

    Status addLightBlock(LightSlot& slot) {
        auto block = cynnl::vk::GpuBuffer::create(
            ctx, kLightStride * kLightsPerBlock, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!block.ok()) return block.status();
        slot.blocks.push_back(std::move(block.value()));
        return Status::success();
    }

    // Region the pass being recorded reads its light from: a new one if the light changed.
    Result<cynnl::vk::BufferSlice> recordLight() {
        if (!hasLight) {
            return Status::error(StatusCode::InvalidArgument, "recordEvaluate: no light, call updateLightDesc first");
        }
        if (lightWritten) return lightRegion;
        if (!explicitFrames && lightSlots[lightSlot].used >= kLightsPerImplicitFrame) {
            lightSlot = (lightSlot + 1u) % static_cast<uint32_t>(lightSlots.size());
            lightSlots[lightSlot].used = 0u;
        }
        LightSlot& slot = lightSlots[lightSlot];
        const uint32_t block = slot.used / kLightsPerBlock;
        if (block == slot.blocks.size()) {
            if (auto st = addLightBlock(slot); !st.ok()) return st;
        }
        const VkDeviceSize offset = kLightStride * (slot.used % kLightsPerBlock);
        if (auto st = slot.blocks[block].uploadHost(&light, sizeof(LightDesc), offset); !st.ok()) return st;
        ++slot.used;
        lightRegion = slot.blocks[block].slice(offset, sizeof(LightDesc));
        lightWritten = true;
        return lightRegion;
    }

    // Makes the batch buffers, for maxWidth x maxHeight, unless they exist.
    Status ensureBatchBuffers() {
        const uint64_t maxPixels = uint64_t(maxWidth) * maxHeight;
        const std::array<std::pair<cynnl::vk::GpuBuffer*, uint32_t>, 3> buffers{{
            {&batchFeaturesBuf, kFeatureDim}, {&batchAuxBuf, 2u}, {&batchNetOutBuf, network.outputDim()}}};
        for (const auto& [buffer, floatsPerPixel] : buffers) {
            if (buffer->valid()) continue;
            auto made = cynnl::vk::GpuBuffer::create(
                ctx, maxPixels * floatsPerPixel * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!made.ok()) return made.status();
            *buffer = std::move(made.value());
        }
        return Status::success();
    }

    bool supports(VkInferMode mode) const noexcept {
        switch (mode) {
        case VkInferMode::Auto:             return true;
        case VkInferMode::InlineFp16:       return kInlineFp16.valid();
        case VkInferMode::InlineCoopVec:    return kInlineCoopVec.valid() && coopVecReady;
        case VkInferMode::InlineBdaFp16:    return bdaEnabled && kInlineBdaFp16.valid();
        case VkInferMode::InlineBdaCoopVec: return bdaEnabled && kInlineBdaCoopVec.valid() && coopVecReady;
        case VkInferMode::InlineDp4a:       return dp4aReady && kInlineDp4a.valid();
        case VkInferMode::BatchCoopMat:
        case VkInferMode::BatchFp16:        return kExtractFeat.valid() && kFinalizeBatch.valid();
        }
        return false;
    }
};

VkNsmSession::VkNsmSession() = default;
VkNsmSession::~VkNsmSession() = default;
VkNsmSession::VkNsmSession(VkNsmSession&&) noexcept = default;
VkNsmSession& VkNsmSession::operator=(VkNsmSession&&) noexcept = default;

Result<VkNsmSession> VkNsmSession::create(const cynnl::vk::VkContext& ctx,
                                          const VkNsmSessionCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNsmSession::create: invalid VkContext");
    }
    NsmConfig cfg = info.config;
    applyPresetDefaults(cfg);
    if (auto st = validateConfig(cfg); !st.ok()) {
        return st;
    }

    const auto& caps = ctx.capabilities();
    const auto netCfg = makeNetworkConfig(cfg);
    const auto compat = cynnl::vk::queryInlineCompatibility(netCfg, caps);

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->config = cfg;
    impl->maxWidth = std::max(info.maxWidth, 64u);
    impl->maxHeight = std::max(info.maxHeight, 64u);
    impl->bdaEnabled = info.enableBdaInline && caps.supportsBufferDeviceAddress && caps.supportsInt64;

    // Pick VkNetwork infer backend aligned with requested VkInferMode
    cynnl::ExecutionBackend reqNetBackend = info.networkInferBackend;
    if (reqNetBackend == cynnl::ExecutionBackend::Auto) {
        if (info.inferMode == VkInferMode::InlineDp4a) {
            reqNetBackend = cynnl::ExecutionBackend::GpuDp4a;
        } else if (info.inferMode == VkInferMode::BatchCoopMat) {
            reqNetBackend = cynnl::ExecutionBackend::GpuCoopMat;
        } else if (info.inferMode == VkInferMode::InlineFp16 ||
                   info.inferMode == VkInferMode::InlineBdaFp16 ||
                   info.inferMode == VkInferMode::BatchFp16) {
            reqNetBackend = cynnl::ExecutionBackend::GpuFp16;
        }
    }

    const uint32_t maxPixels = impl->maxWidth * impl->maxHeight;
    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = netCfg;
    nci.maxBatchSize = maxPixels;
    nci.maxInferBatchSize = maxPixels;
    nci.inferBackend = reqNetBackend;
    nci.enableTraining = false;
    nci.enableFusedInference = true;
    nci.maxFramesInFlight = info.maxFramesInFlight;
    nci.deviceAddressBuffers = impl->bdaEnabled;
    nci.imageInference = info.enableImageInference && caps.supportsStorageImageWriteWithoutFormat;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!netRes.ok()) {
        return netRes.status();
    }
    impl->network = std::move(netRes.value());

    cynnl::vk::DescriptorArenaDesc ad{};
    ad.frameSlots = std::max(info.maxFramesInFlight, 2u);
    ad.maxBuffersPerSet = 16u;
    ad.maxImagesPerSet = 10u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, ad);
    if (!arenaRes.ok()) {
        return arenaRes.status();
    }
    impl->arena = std::move(arenaRes.value());

    // Host-visible descriptor & metadata buffers
    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags storageHostUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    impl->lightSlots.resize(ad.frameSlots);
    for (auto& slot : impl->lightSlots) {
        if (auto st = impl->addLightBlock(slot); !st.ok()) return st;
    }

    auto nbRes = cynnl::vk::GpuBuffer::create(ctx, sizeof(FeatureNormalization), storageHostUsage, hostMem);
    if (!nbRes.ok()) return nbRes.status();
    impl->normBuf = std::move(nbRes.value());
    FeatureNormalization defaultNorm{};
    if (auto st = impl->normBuf.uploadHost(&defaultNorm, sizeof(FeatureNormalization)); !st.ok()) return st;

    auto edM = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, false);
    if (!edM.ok()) return edM.status();
    impl->evalDescMaster = std::move(edM.value());

    auto edE = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, true);
    if (!edE.ok()) return edE.status();
    impl->evalDescEma = std::move(edE.value());

    if (impl->bdaEnabled) {
        auto bm = cynnl::vk::GpuBuffer::create(ctx, sizeof(cynnl::vk::InlineInferAddresses), storageHostUsage, hostMem);
        if (!bm.ok()) return bm.status();
        impl->bdaAddrsMasterBuf = std::move(bm.value());
        auto be = cynnl::vk::GpuBuffer::create(ctx, sizeof(cynnl::vk::InlineInferAddresses), storageHostUsage, hostMem);
        if (!be.ok()) return be.status();
        impl->bdaAddrsEmaBuf = std::move(be.value());
        if (auto st = impl->refreshInlineMetadata(); !st.ok()) return st;
    }

    // Compile / create compute pipelines (required + optional hardware-accelerated paths)
    const IShaderBinarySource* ssrc = info.shaderSource;
    auto reqPipe = [&](std::string_view name, uint32_t bufs, uint32_t sImgs, uint32_t stImgs, uint32_t pcBytes,
                       cynnl::vk::ComputeKernel& dst) -> Status {
        auto k = makeKernel(ctx, ssrc, name, bufs, sImgs, stImgs, pcBytes);
        if (!k.ok()) return k.status();
        dst = std::move(k.value());
        return Status::success();
    };

    if (auto st = reqPipe("sm_pyramid_init", 0u, 1u, 1u, 16u, impl->kPyrInit); !st.ok()) return st;
    if (auto st = reqPipe("sm_pyramid_down", 0u, 1u, 1u, 24u, impl->kPyrDown); !st.ok()) return st;
    if (auto st = reqPipe("nsm_eval_inline_fp16", 11u, 3u, 1u, 24u, impl->kInlineFp16); !st.ok()) return st;
    if (auto st = reqPipe("nsm_extract_features", 4u, 3u, 0u, 16u, impl->kExtractFeat); !st.ok()) return st;
    if (auto st = reqPipe("nsm_finalize_batch", 2u, 0u, 1u, 16u, impl->kFinalizeBatch); !st.ok()) return st;
    if (auto st = reqPipe("nsm_analytical", 1u, 3u, 1u, 24u, impl->kAnalytical); !st.ok()) return st;
    if (auto st = reqPipe("nsm_temporal", 0u, 7u, 1u, 32u, impl->kTemporal); !st.ok()) return st;

    // Optional BDA FP16 kernel (only when BDA is requested)
    if (impl->bdaEnabled &&
        (info.inferMode == VkInferMode::Auto || info.inferMode == VkInferMode::InlineBdaFp16)) {
        if (auto k = makeKernel(ctx, ssrc, "nsm_eval_inline_bda_fp16", 4u, 3u, 1u, 24u); k.ok()) {
            impl->kInlineBdaFp16 = std::move(k.value());
        }
    }

    // Optional CoopVec inline kernels (only when device + topology support CoopVec and mode requests it)
    impl->coopVecReady = compat.coopVec.supported &&
                         (impl->network.activeInferBackend() == cynnl::ExecutionBackend::GpuCoopVec) &&
                         std::ranges::find(kCoopVecWidths, cfg.hiddenWidth) != kCoopVecWidths.end();
    const std::array<uint32_t, 1> widthSpec{cfg.hiddenWidth};
    if (impl->coopVecReady) {
        if (info.inferMode == VkInferMode::Auto || info.inferMode == VkInferMode::InlineCoopVec) {
            if (auto k = makeKernel(ctx, ssrc, "nsm_eval_inline_coopvec", 11u, 3u, 1u, 24u, widthSpec); k.ok()) {
                impl->kInlineCoopVec = std::move(k.value());
            }
        }
        if (impl->bdaEnabled &&
            (info.inferMode == VkInferMode::Auto || info.inferMode == VkInferMode::InlineBdaCoopVec)) {
            if (auto k = makeKernel(ctx, ssrc, "nsm_eval_inline_bda_coopvec", 4u, 3u, 1u, 24u, widthSpec); k.ok()) {
                impl->kInlineBdaCoopVec = std::move(k.value());
            }
        }
    }

    // Optional INT8 DP4a inline kernel
    impl->dp4aReady = compat.dp4a.supported;
    if (impl->dp4aReady &&
        (info.inferMode == VkInferMode::Auto || info.inferMode == VkInferMode::InlineDp4a)) {
        if (auto k = makeKernel(ctx, ssrc, "nsm_eval_inline_dp4a", 10u, 3u, 1u, 24u); k.ok()) {
            impl->kInlineDp4a = std::move(k.value());
        }
    }

    // Resolve default infer mode
    if (info.inferMode != VkInferMode::Auto && impl->supports(info.inferMode)) {
        impl->resolvedMode = info.inferMode;
    } else if (impl->supports(VkInferMode::InlineCoopVec)) {
        impl->resolvedMode = VkInferMode::InlineCoopVec;
    } else if (impl->network.activeInferBackend() == cynnl::ExecutionBackend::GpuCoopMat &&
               impl->supports(VkInferMode::BatchCoopMat)) {
        impl->resolvedMode = VkInferMode::BatchCoopMat;
    } else {
        impl->resolvedMode = VkInferMode::InlineFp16;
    }
    if (impl->resolvedMode == VkInferMode::BatchCoopMat || impl->resolvedMode == VkInferMode::BatchFp16) {
        if (auto st = impl->ensureBatchBuffers(); !st.ok()) return st;
    }

    VkNsmSession sess{};
    sess.impl_ = std::move(impl);
    return sess;
}

void VkNsmSession::beginFrame(uint32_t frameSlot) noexcept {
    if (!impl_) return;
    impl_->arena.beginFrame(frameSlot);
    impl_->network.beginFrame(frameSlot);
    impl_->explicitFrames = true;
    impl_->lightSlot = frameSlot % static_cast<uint32_t>(impl_->lightSlots.size());
    impl_->lightSlots[impl_->lightSlot].used = 0u;
    impl_->lightWritten = false;
}

Status VkNsmSession::uploadFromCpu(VkQueue queue, VkCommandPool cmdPool,
                                   const cynnl::CpuNetwork& cpuNet,
                                   const FeatureNormalization& norm) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNsmSession: uninitialized");
    if (auto st = impl_->network.uploadFromCpu(queue, cmdPool, cpuNet); !st.ok()) {
        return st;
    }
    if (auto st = impl_->normBuf.uploadHost(&norm, sizeof(FeatureNormalization)); !st.ok()) {
        return st;
    }
    return impl_->refreshInlineMetadata();
}

uint64_t VkNsmSession::uploadStagingBytes() const noexcept {
    if (!impl_) return 0u;
    return cynnl::alignUp64(impl_->network.uploadStagingBytes(), 256u) + sizeof(FeatureNormalization);
}

Status VkNsmSession::recordUploadFromCpu(VkCommandBuffer cmd,
                                         const cynnl::CpuNetwork& cpuNet,
                                         const FeatureNormalization& norm,
                                         const cynnl::vk::StagingRange& staging) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNsmSession: uninitialized");
    const uint64_t netBytes = impl_->network.uploadStagingBytes();
    const uint64_t normOff = cynnl::alignUp64(netBytes, 256u);
    if (staging.buffer.size < normOff + sizeof(FeatureNormalization) || staging.mapped == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "VkNsmSession::recordUploadFromCpu: staging too small");
    }

    cynnl::vk::StagingRange netRange{};
    netRange.buffer = {staging.buffer.buffer, staging.buffer.offset, netBytes, staging.buffer.address};
    netRange.mapped = staging.mapped;
    if (auto st = impl_->network.recordUploadFromCpu(cmd, cpuNet, netRange); !st.ok()) {
        return st;
    }

    auto* normDstPtr = static_cast<uint8_t*>(staging.mapped) + normOff;
    std::memcpy(normDstPtr, &norm, sizeof(FeatureNormalization));
    VkBufferCopy copy{};
    copy.srcOffset = staging.buffer.offset + normOff;
    copy.dstOffset = 0u;
    copy.size = sizeof(FeatureNormalization);
    impl_->ctx.table().vkCmdCopyBuffer(cmd, staging.buffer.buffer, impl_->normBuf.handle(), 1u, &copy);
    impl_->ctx.barrierTransferToCompute(cmd);
    return impl_->refreshInlineMetadata();
}

Status VkNsmSession::updateLightDesc(const LightDesc& light) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNsmSession: uninitialized");
    if (auto st = validateLightDesc(light); !st.ok()) return st;
    impl_->light = light;
    impl_->hasLight = true;
    impl_->lightWritten = false;
    return Status::success();
}

Status VkNsmSession::recordBuildPyramid(VkCommandBuffer cmd,
                                        VkImageView shadowMapArrayView,
                                        VkImageLayout shadowMapLayout,
                                        const VkImageResource& pyramidImage,
                                        uint32_t cascadeCount) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNsmSession: uninitialized");
    if (!pyramidImage.valid() || pyramidImage.mipLevels() < kPyramidLevels ||
        cascadeCount == 0u || cascadeCount > pyramidImage.arrayLayers()) {
        return Status::error(StatusCode::InvalidArgument, "recordBuildPyramid: invalid pyramid image or cascadeCount");
    }

    // Transition all pyramid mips -> GENERAL for storage writes
    pyramidImage.recordTransition(
        cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // Mip 0: init from R32F shadow map array
    {
        struct InitPC { uint32_t w, h, cascades, pad0; } pc{
            pyramidImage.width(), pyramidImage.height(), cascadeCount, 0u};
        const std::array<cynnl::vk::ImageBinding, 2> imgs{{
            {shadowMapArrayView, shadowMapLayout},
            {pyramidImage.mipView(0u), VK_IMAGE_LAYOUT_GENERAL}
        }};
        if (auto st = impl_->kPyrInit.bind(cmd, {}, imgs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kPyrInit.dispatch(cmd, divUp(pc.w, 8u), divUp(pc.h, 8u), cascadeCount);
    }

    // Mips 1..4: hierarchical 2x2 min/mean/m2/max reductions
    uint32_t srcW = pyramidImage.width();
    uint32_t srcH = pyramidImage.height();
    for (uint32_t mip = 1u; mip < kPyramidLevels; ++mip) {
        // Transition previous mip GENERAL -> SHADER_READ_ONLY_OPTIMAL
        pyramidImage.recordTransition(
            cmd, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            mip - 1u, 1u);

        const uint32_t dstW = std::max(1u, srcW >> 1u);
        const uint32_t dstH = std::max(1u, srcH >> 1u);
        struct DownPC { uint32_t srcW, srcH, dstW, dstH, cascades, pad0; } pc{
            srcW, srcH, dstW, dstH, cascadeCount, 0u};
        const std::array<cynnl::vk::ImageBinding, 2> imgs{{
            {pyramidImage.mipView(mip - 1u), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {pyramidImage.mipView(mip), VK_IMAGE_LAYOUT_GENERAL}
        }};
        if (auto st = impl_->kPyrDown.bind(cmd, {}, imgs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kPyrDown.dispatch(cmd, divUp(dstW, 8u), divUp(dstH, 8u), cascadeCount);

        srcW = dstW;
        srcH = dstH;
    }

    // Transition final mip 4 GENERAL -> SHADER_READ_ONLY_OPTIMAL so full pyramid is readable
    pyramidImage.recordTransition(
        cmd, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        kPyramidLevels - 1u, 1u);

    return Status::success();
}

Status VkNsmSession::recordEvaluate(VkCommandBuffer cmd, const VkEvaluateInputs& in) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNsmSession: uninitialized");
    if (in.width == 0u || in.height == 0u || in.width > impl_->maxWidth || in.height > impl_->maxHeight) {
        return Status::error(StatusCode::InvalidArgument, "recordEvaluate: dimensions out of bounds");
    }

    const Backend activeBackend = in.overrideBackend ? *in.overrideBackend : impl_->config.backend;
    const uint32_t gx = divUp(in.width, 8u);
    const uint32_t gy = divUp(in.height, 8u);

    const auto lightRes = impl_->recordLight();
    if (!lightRes.ok()) return lightRes.status();
    const cynnl::vk::BufferSlice lightSlice = lightRes.value();

    // Analytical fallback path (Hard SM / PCF16 / PCSS)
    if (activeBackend != Backend::Neural) {
        struct AnaPC { uint32_t w, h, smW, smH, mode, pad0; } pc{
            in.width, in.height, in.shadowMapWidth, in.shadowMapHeight,
            static_cast<uint32_t>(activeBackend), 0u};
        const std::array<cynnl::vk::BufferSlice, 1> bufs{{lightSlice}};
        const std::array<cynnl::vk::ImageBinding, 4> imgs{{
            {in.worldPosDepthView, in.worldPosDepthLayout},
            {in.worldNormalView, in.worldNormalLayout},
            {in.pyramidArrayView, in.pyramidLayout},
            {in.outputShadowView, in.outputShadowLayout}
        }};
        if (auto st = impl_->kAnalytical.bind(cmd, bufs, imgs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kAnalytical.dispatch(cmd, gx, gy, 1u);
        return Status::success();
    }

    VkInferMode mode = in.overrideInferMode ? *in.overrideInferMode : impl_->resolvedMode;
    if (mode == VkInferMode::Auto) {
        mode = impl_->resolvedMode;
    }
    if (!impl_->supports(mode)) {
        return Status::error(StatusCode::Unsupported,
                             std::string("recordEvaluate: infer mode unsupported on this device/network: ") +
                             vkInferModeName(mode));
    }

    const auto& evalDescBuf = in.useEmaWeights ? impl_->evalDescEma : impl_->evalDescMaster;
    const auto bindings = cynnl::vk::inlineInferBindings(impl_->network, in.useEmaWeights);
    const std::array<cynnl::vk::ImageBinding, 4> evalImgs{{
        {in.worldPosDepthView, in.worldPosDepthLayout},
        {in.worldNormalView, in.worldNormalLayout},
        {in.pyramidArrayView, in.pyramidLayout},
        {in.outputShadowView, in.outputShadowLayout}
    }};

    struct EvalPC { uint32_t w, h, smW, smH, outMode, netId; } pc{
        in.width, in.height, in.shadowMapWidth, in.shadowMapHeight,
        static_cast<uint32_t>(impl_->config.outputMode), 0u};

    if (mode == VkInferMode::InlineFp16 || mode == VkInferMode::InlineCoopVec) {
        using B = cynnl::vk::InlineBinding;
        const std::array<cynnl::vk::BufferSlice, 11> bufs{{
            lightSlice,
            impl_->normBuf.slice(),
            evalDescBuf.slice(),
            bindings[B::EncodingSlices],
            bindings[B::GridLevels],
            bindings[B::EncodingParamsFp16],
            bindings[B::MlpLayers],
            bindings[B::MlpFp16],
            bindings[B::CoopLayers],
            bindings[B::CoopWeights],
            bindings[B::CoopBiases]
        }};
        auto& kern = (mode == VkInferMode::InlineCoopVec) ? impl_->kInlineCoopVec : impl_->kInlineFp16;
        if (auto st = kern.bind(cmd, bufs, evalImgs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        kern.dispatch(cmd, gx, gy, 1u);
        return Status::success();
    }

    if (mode == VkInferMode::InlineBdaFp16 || mode == VkInferMode::InlineBdaCoopVec) {
        const auto& addrBuf = in.useEmaWeights ? impl_->bdaAddrsEmaBuf : impl_->bdaAddrsMasterBuf;
        const std::array<cynnl::vk::BufferSlice, 4> bufs{{
            lightSlice,
            impl_->normBuf.slice(),
            evalDescBuf.slice(),
            addrBuf.slice()
        }};
        auto& kern = (mode == VkInferMode::InlineBdaCoopVec) ? impl_->kInlineBdaCoopVec : impl_->kInlineBdaFp16;
        if (auto st = kern.bind(cmd, bufs, evalImgs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        kern.dispatch(cmd, gx, gy, 1u);
        return Status::success();
    }

    if (mode == VkInferMode::InlineDp4a) {
        using B = cynnl::vk::InlineBinding;
        const std::array<cynnl::vk::BufferSlice, 10> bufs{{
            lightSlice,
            impl_->normBuf.slice(),
            evalDescBuf.slice(),
            bindings[B::EncodingSlices],
            bindings[B::GridLevels],
            bindings[B::EncodingParamsFp16],
            bindings[B::MlpLayers],
            bindings[B::Int8Weights],
            bindings[B::Int8Scales],
            bindings[B::MlpFp32]
        }};
        if (auto st = impl_->kInlineDp4a.bind(cmd, bufs, evalImgs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kInlineDp4a.dispatch(cmd, gx, gy, 1u);
        return Status::success();
    }

    // Batch path (GpuCoopMat / GpuFp16 via VkNetwork::recordInfer)
    if (auto st = impl_->ensureBatchBuffers(); !st.ok()) return st;
    // An earlier pass, of another light or of the frame before, may still read these buffers.
    impl_->ctx.barrierComputeToCompute(cmd);
    const uint32_t nPix = in.width * in.height;
    const uint32_t outDim = impl_->network.outputDim();
    {
        struct ExtPC { uint32_t w, h, smW, smH; } epc{
            in.width, in.height, in.shadowMapWidth, in.shadowMapHeight};
        const std::array<cynnl::vk::BufferSlice, 4> bufs{{
            lightSlice,
            impl_->normBuf.slice(),
            impl_->batchFeaturesBuf.slice(0u, uint64_t(nPix) * kFeatureDim * sizeof(float)),
            impl_->batchAuxBuf.slice(0u, uint64_t(nPix) * 2u * sizeof(float))
        }};
        const std::array<cynnl::vk::ImageBinding, 3> imgs{{
            {in.worldPosDepthView, in.worldPosDepthLayout},
            {in.worldNormalView, in.worldNormalLayout},
            {in.pyramidArrayView, in.pyramidLayout}
        }};
        if (auto st = impl_->kExtractFeat.bind(cmd, bufs, imgs, &epc, sizeof(epc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kExtractFeat.dispatch(cmd, gx, gy, 1u);
    }

    impl_->ctx.barrierComputeToCompute(cmd);

    if (auto st = impl_->network.recordInfer(
            cmd,
            impl_->batchFeaturesBuf.slice(0u, uint64_t(nPix) * kFeatureDim * sizeof(float)),
            impl_->batchNetOutBuf.slice(0u, uint64_t(nPix) * outDim * sizeof(float)),
            nPix, in.useEmaWeights, 0u);
        !st.ok()) {
        return st;
    }

    impl_->ctx.barrierComputeToCompute(cmd);

    {
        struct FinPC { uint32_t w, h, outMode, pad0; } fpc{
            in.width, in.height, static_cast<uint32_t>(impl_->config.outputMode), 0u};
        const std::array<cynnl::vk::BufferSlice, 2> bufs{{
            impl_->batchNetOutBuf.slice(0u, uint64_t(nPix) * outDim * sizeof(float)),
            impl_->batchAuxBuf.slice(0u, uint64_t(nPix) * 2u * sizeof(float))
        }};
        const std::array<cynnl::vk::ImageBinding, 1> imgs{{
            {in.outputShadowView, in.outputShadowLayout}
        }};
        if (auto st = impl_->kFinalizeBatch.bind(cmd, bufs, imgs, &fpc, sizeof(fpc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kFinalizeBatch.dispatch(cmd, gx, gy, 1u);
    }

    return Status::success();
}

Status VkNsmSession::recordTemporal(VkCommandBuffer cmd, const VkTemporalInputs& in) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNsmSession: uninitialized");
    if (in.width == 0u || in.height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "recordTemporal: invalid dimensions");
    }
    const auto& tc = impl_->config.temporal;
    struct TempPC {
        uint32_t w, h;
        float historyWeight, depthRejectRel, normalRejectDot, neighborhoodClamp;
        uint32_t enabled;
        float minDepth;
    } pc{
        in.width, in.height, tc.historyWeight, tc.depthRejectRel,
        tc.normalRejectDot, tc.neighborhoodClamp, tc.enabled ? 1u : 0u,
        0.1f * impl_->light.unitsPerMeter
    };
    const std::array<cynnl::vk::ImageBinding, 8> imgs{{
        {in.currShadowView, in.sampledLayout},
        {in.prevShadowView, in.sampledLayout},
        {in.currPosDepthView, in.sampledLayout},
        {in.prevPosDepthView, in.sampledLayout},
        {in.currNormalView, in.sampledLayout},
        {in.prevNormalView, in.sampledLayout},
        {in.motionVectorsView, in.sampledLayout},
        {in.outShadowView, in.outLayout}
    }};
    if (auto st = impl_->kTemporal.bind(cmd, {}, imgs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->kTemporal.dispatch(cmd, divUp(in.width, 8u), divUp(in.height, 8u), 1u);
    return Status::success();
}

const cynnl::vk::VkNetwork& VkNsmSession::network() const noexcept { return impl_->network; }
cynnl::vk::VkNetwork& VkNsmSession::network() noexcept { return impl_->network; }
const NsmConfig& VkNsmSession::config() const noexcept { return impl_->config; }
NsmConfig& VkNsmSession::config() noexcept { return impl_->config; }
VkInferMode VkNsmSession::resolvedInferMode() const noexcept {
    return impl_ ? impl_->resolvedMode : VkInferMode::InlineFp16;
}
bool VkNsmSession::supportsInferMode(VkInferMode mode) const noexcept {
    return impl_ && impl_->supports(mode);
}

} // namespace cynsm::vk
