// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/test_scene.hpp"
#include "cynsm/vk/vk_session.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/headless_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace cynsm::vk_test {

struct GpuFrameResources {
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t smWidth = 0u;
    uint32_t smHeight = 0u;
    uint32_t cascadeCount = 1u;

    cynsm::vk::VkImageResource posDepthImg;
    cynsm::vk::VkImageResource normalImg;
    cynsm::vk::VkImageResource motionImg;
    cynsm::vk::VkImageResource shadowMapArray;
    cynsm::vk::VkImageResource pyramidArray;
    cynsm::vk::VkImageResource outShadowImg;
};

inline Status uploadImage2D(const cynnl::vk::HeadlessHost& host,
                            const cynsm::vk::VkImageResource& img,
                            const void* srcData,
                            VkDeviceSize byteSize,
                            uint32_t layerCount = 1u) {
    auto stageRes = cynnl::vk::GpuBuffer::create(
        host.ctx(), byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stageRes.ok()) return stageRes.status();
    if (auto st = stageRes.value().uploadHost(srcData, byteSize); !st.ok()) return st;

    return host.submitAndWait([&](VkCommandBuffer cmd) {
        img.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0u;
        region.imageSubresource.baseArrayLayer = 0u;
        region.imageSubresource.layerCount = layerCount;
        region.imageExtent = {img.width(), img.height(), 1u};
        host.ctx().table().vkCmdCopyBufferToImage(
            cmd, stageRes.value().handle(), img.image(),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
        img.recordTransition(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
}

inline Result<std::vector<float>> downloadImageR32F(const cynnl::vk::HeadlessHost& host,
                                                    const cynsm::vk::VkImageResource& img,
                                                    VkImageLayout currentLayout) {
    const size_t nPix = static_cast<size_t>(img.width()) * img.height();
    const VkDeviceSize byteSize = nPix * sizeof(float);
    auto stageRes = cynnl::vk::GpuBuffer::create(
        host.ctx(), byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stageRes.ok()) return stageRes.status();

    auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
        img.recordTransition(cmd, currentLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0u;
        region.imageSubresource.baseArrayLayer = 0u;
        region.imageSubresource.layerCount = 1u;
        region.imageExtent = {img.width(), img.height(), 1u};
        host.ctx().table().vkCmdCopyImageToBuffer(
            cmd, img.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            stageRes.value().handle(), 1u, &region);
        host.ctx().barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    std::vector<float> out(nPix);
    if (auto dst = stageRes.value().downloadHost(out.data(), byteSize); !dst.ok()) return dst;
    return out;
}

inline Result<GpuFrameResources> uploadRenderedFrame(const cynnl::vk::HeadlessHost& host,
                                                     const cynsm::RenderedFrame& frame) {
    GpuFrameResources g{};
    g.width = frame.width;
    g.height = frame.height;
    g.cascadeCount = frame.light.cascadeCount;
    g.smWidth = frame.light.cascades[0].width;
    g.smHeight = frame.light.cascades[0].height;

    const size_t nPix = static_cast<size_t>(g.width) * g.height;
    std::vector<float> posDepth(nPix * 4u);
    std::vector<float> normal(nPix * 4u);
    std::vector<float> motion(nPix * 2u);
    for (size_t i = 0; i < nPix; ++i) {
        posDepth[i * 4u + 0u] = frame.worldPos[i].x;
        posDepth[i * 4u + 1u] = frame.worldPos[i].y;
        posDepth[i * 4u + 2u] = frame.worldPos[i].z;
        posDepth[i * 4u + 3u] = frame.linearDepth[i];
        normal[i * 4u + 0u] = frame.worldNormal[i].x;
        normal[i * 4u + 1u] = frame.worldNormal[i].y;
        normal[i * 4u + 2u] = frame.worldNormal[i].z;
        normal[i * 4u + 3u] = 0.0f;
        motion[i * 2u + 0u] = frame.motionVectors[i].x;
        motion[i * 2u + 1u] = frame.motionVectors[i].y;
    }

    const VkImageUsageFlags sampledUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto rPos = cynsm::vk::VkImageResource::create(
        host.ctx(), g.width, g.height, VK_FORMAT_R32G32B32A32_SFLOAT, sampledUsage);
    if (!rPos.ok()) return rPos.status();
    g.posDepthImg = std::move(rPos.value());
    if (auto st = uploadImage2D(host, g.posDepthImg, posDepth.data(), posDepth.size() * sizeof(float)); !st.ok()) return st;

    auto rNorm = cynsm::vk::VkImageResource::create(
        host.ctx(), g.width, g.height, VK_FORMAT_R32G32B32A32_SFLOAT, sampledUsage);
    if (!rNorm.ok()) return rNorm.status();
    g.normalImg = std::move(rNorm.value());
    if (auto st = uploadImage2D(host, g.normalImg, normal.data(), normal.size() * sizeof(float)); !st.ok()) return st;

    auto rMot = cynsm::vk::VkImageResource::create(
        host.ctx(), g.width, g.height, VK_FORMAT_R32G32_SFLOAT, sampledUsage);
    if (!rMot.ok()) return rMot.status();
    g.motionImg = std::move(rMot.value());
    if (auto st = uploadImage2D(host, g.motionImg, motion.data(), motion.size() * sizeof(float)); !st.ok()) return st;

    // Pack all cascade shadow maps contiguously into a 2D array
    const size_t smPix = static_cast<size_t>(g.smWidth) * g.smHeight;
    std::vector<float> smPacked(smPix * g.cascadeCount, 1.0f);
    for (uint32_t c = 0u; c < g.cascadeCount; ++c) {
        std::memcpy(smPacked.data() + c * smPix, frame.shadowMaps[c].data(), smPix * sizeof(float));
    }

    auto rSm = cynsm::vk::VkImageResource::create(
        host.ctx(), g.smWidth, g.smHeight, VK_FORMAT_R32_SFLOAT,
        sampledUsage, 1u, g.cascadeCount, /*forceArrayView=*/true);
    if (!rSm.ok()) return rSm.status();
    g.shadowMapArray = std::move(rSm.value());
    if (auto st = uploadImage2D(host, g.shadowMapArray, smPacked.data(),
                                smPacked.size() * sizeof(float), g.cascadeCount); !st.ok()) return st;

    auto rPyr = cynsm::vk::VkImageResource::create(
        host.ctx(), g.smWidth, g.smHeight, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        cynsm::kPyramidLevels, g.cascadeCount, /*forceArrayView=*/true);
    if (!rPyr.ok()) return rPyr.status();
    g.pyramidArray = std::move(rPyr.value());

    auto rOut = cynsm::vk::VkImageResource::create(
        host.ctx(), g.width, g.height, VK_FORMAT_R32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (!rOut.ok()) return rOut.status();
    g.outShadowImg = std::move(rOut.value());

    return g;
}

// Inputs of recordEvaluate for a frame uploaded by uploadRenderedFrame, written to g.outShadowImg.
inline cynsm::vk::VkEvaluateInputs evaluateInputs(const GpuFrameResources& g) {
    cynsm::vk::VkEvaluateInputs in{};
    in.width = g.width;
    in.height = g.height;
    in.shadowMapWidth = g.smWidth;
    in.shadowMapHeight = g.smHeight;
    in.worldPosDepthView = g.posDepthImg.fullView();
    in.worldNormalView = g.normalImg.fullView();
    in.pyramidArrayView = g.pyramidArray.fullView();
    in.outputShadowView = g.outShadowImg.fullView();
    return in;
}

inline Status buildPyramid(const cynnl::vk::HeadlessHost& host,
                           cynsm::vk::VkNsmSession& sess,
                           const GpuFrameResources& g) {
    Status st = Status::success();
    auto submitted = host.submitAndWait([&](VkCommandBuffer cmd) {
        st = sess.recordBuildPyramid(cmd, g.shadowMapArray.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     g.pyramidArray, g.cascadeCount);
    });
    return submitted.ok() ? st : submitted;
}

// Texels (zMin, zMean, zMeanSq, zMax) of a level of cascade 0, after buildPyramid.
inline Result<std::vector<float>> downloadPyramidLevel(const cynnl::vk::HeadlessHost& host,
                                                       const GpuFrameResources& g, uint32_t mip) {
    const uint32_t w = std::max(1u, g.smWidth >> mip), h = std::max(1u, g.smHeight >> mip);
    std::vector<float> out(static_cast<size_t>(w) * h * 4u);
    const VkDeviceSize byteSize = out.size() * sizeof(float);
    auto stage = cynnl::vk::GpuBuffer::create(
        host.ctx(), byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) return stage.status();
    auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
        g.pyramidArray.recordTransition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0u, 1u};
        region.imageExtent = {w, h, 1u};
        host.ctx().table().vkCmdCopyImageToBuffer(cmd, g.pyramidArray.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                  stage.value().handle(), 1u, &region);
        g.pyramidArray.recordTransition(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        host.ctx().barrierToHost(cmd);
    });
    if (!st.ok()) return st;
    if (auto dst = stage.value().downloadHost(out.data(), byteSize); !dst.ok()) return dst;
    return out;
}

// Evaluates one frame with the light the session holds and reads the visibility back.
inline Result<std::vector<float>> evaluateFrame(const cynnl::vk::HeadlessHost& host,
                                                cynsm::vk::VkNsmSession& sess,
                                                const GpuFrameResources& g,
                                                cynsm::Backend backend,
                                                cynsm::vk::VkInferMode mode = cynsm::vk::VkInferMode::Auto) {
    auto in = evaluateInputs(g);
    in.overrideBackend = &backend;
    in.overrideInferMode = &mode;
    Status st = Status::success();
    auto submitted = host.submitAndWait([&](VkCommandBuffer cmd) {
        g.outShadowImg.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        st = sess.recordEvaluate(cmd, in);
    });
    if (!submitted.ok()) return submitted;
    if (!st.ok()) return st;
    return downloadImageR32F(host, g.outShadowImg, VK_IMAGE_LAYOUT_GENERAL);
}

struct ImageDiff {
    double mae = 0.0;
    float maxAbs = 0.0f;
};

// Infinite difference when the sizes differ or a value is not finite.
inline ImageDiff compareImages(std::span<const float> a, std::span<const float> b) {
    ImageDiff d{};
    if (a.size() != b.size() || a.empty()) {
        return {std::numeric_limits<double>::infinity(), std::numeric_limits<float>::infinity()};
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const float e = std::abs(a[i] - b[i]);
        if (!std::isfinite(e)) {
            return {std::numeric_limits<double>::infinity(), std::numeric_limits<float>::infinity()};
        }
        d.mae += e;
        d.maxAbs = std::max(d.maxAbs, e);
    }
    d.mae /= static_cast<double>(a.size());
    return d;
}

} // namespace cynsm::vk_test
