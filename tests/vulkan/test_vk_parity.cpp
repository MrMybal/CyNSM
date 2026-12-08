// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynsm/core/cpu_session.hpp"
#include "cynsm/vk/shader_source.hpp"
#include "cynsm/vk/vk_session.hpp"
#include "cynnl/core/parity.hpp"
#include "vk_test_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

TEST_CASE("Vulkan CPU vs GPU parity: FP16, BDA, DP4a, CoopMat, CoopVec, Analytical PCSS, SpirvLibrary, StagingRange") {
    cynnl::vk::HeadlessHostOptions ho{};
    ho.printDeviceSummary = true;
    auto hostRes = cynnl::vk::HeadlessHost::create(ho);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();
    const auto& caps = host.ctx().capabilities();
    MESSAGE("Testing on Vulkan GPU: ", caps.deviceName,
            " | CoopVec=", caps.supportsCoopVec,
            " | CoopMat=", caps.supportsCoopMat,
            " | DP4a=", caps.supportsDp4a,
            " | BDA=", caps.supportsBufferDeviceAddress);

    // 1. Verify external SpirvLibrary loading (CYNSM_EMBED_SPIRV=OFF support)
    cynsm::vk::SpirvLibrary spirvLib;
    auto loadCountRes = spirvLib.loadDirectory(CYNSM_SPIRV_DIR, /*requireAll=*/true);
    REQUIRE(loadCountRes.ok());
    CHECK(loadCountRes.value() == cynsm::vk::spirvPrograms().size());

    // 2. Render 3D scene frame (2-cascade CSM, 512^2 SM)
    cynsm::ShadowTestScene scene;
    cynsm::SceneRenderOptions ro{};
    ro.width = 128u;
    ro.height = 96u;
    ro.shadowMapRes = 512u;
    ro.cascadeCount = 2u;
    ro.computeGroundTruth = false;
    const auto frame = scene.render(cynsm::ShadowTestScene::heroCamera(), ro);
    const size_t nPix = static_cast<size_t>(frame.width) * frame.height;

    auto gpuFrameRes = cynsm::vk_test::uploadRenderedFrame(host, frame);
    REQUIRE(gpuFrameRes.ok());
    auto& gf = gpuFrameRes.value();

    // 3. Create CPU reference session (Balanced 2x32, supports CoopVec + CoopMat + DP4a + FP16)
    cynsm::NsmConfig cfg{};
    cfg.preset = cynsm::Preset::Balanced;
    cfg.seed = 2026ull;
    auto cpuRes = cynsm::CpuNsmSession::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpuSess = cpuRes.value();

    std::vector<float> cpuNeuralFp32(nPix), cpuPcss(nPix), cpuPcf16(nPix), cpuHard(nPix);
    cynsm::Backend bN = cynsm::Backend::Neural;
    cynsm::Backend bPcss = cynsm::Backend::AnalyticalPcss;
    cynsm::Backend bPcf = cynsm::Backend::Pcf16;
    cynsm::Backend bHard = cynsm::Backend::HardShadowMap;

    REQUIRE(cpuSess.evaluate(frame.gbufferView(), frame.light, frame.pyramids, cpuNeuralFp32, nullptr, &bN).ok());
    REQUIRE(cpuSess.evaluate(frame.gbufferView(), frame.light, frame.pyramids, cpuPcss, nullptr, &bPcss).ok());
    REQUIRE(cpuSess.evaluate(frame.gbufferView(), frame.light, frame.pyramids, cpuPcf16, nullptr, &bPcf).ok());
    REQUIRE(cpuSess.evaluate(frame.gbufferView(), frame.light, frame.pyramids, cpuHard, nullptr, &bHard).ok());

    // 4. Create VkNsmSession using external SpirvLibrary & upload weights via non-blocking StagingRange
    cynsm::vk::VkNsmSessionCreateInfo sci{};
    sci.config = cfg;
    sci.maxWidth = frame.width;
    sci.maxHeight = frame.height;
    sci.inferMode = cynsm::vk::VkInferMode::Auto;
    sci.enableBdaInline = true;
    sci.shaderSource = &spirvLib;

    auto vkSessRes = cynsm::vk::VkNsmSession::create(host.ctx(), sci);
    REQUIRE(vkSessRes.ok());
    auto& vkSess = vkSessRes.value();
    REQUIRE(vkSess.updateLightDesc(frame.light).ok());

    const uint64_t stagingBytes = vkSess.uploadStagingBytes();
    auto stageBufRes = cynnl::vk::GpuBuffer::create(
        host.ctx(), stagingBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(stageBufRes.ok());
    void* mapped = nullptr;
    REQUIRE(host.ctx().table().vkMapMemory(host.device(), stageBufRes.value().memory(), 0u, stagingBytes, 0u, &mapped) == VK_SUCCESS);

    cynnl::vk::StagingRange sr{stageBufRes.value().slice(), mapped};
    cynsm::Status recSt = cynsm::Status::success();
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        recSt = vkSess.recordUploadFromCpu(cmd, cpuSess.network(), cpuSess.normalization(), sr);
        if (!recSt.ok()) return;
        recSt = vkSess.recordBuildPyramid(cmd, gf.shadowMapArray.fullView(),
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          gf.pyramidArray, frame.light.cascadeCount);
    }).ok());
    host.ctx().table().vkUnmapMemory(host.device(), stageBufRes.value().memory());
    REQUIRE(recSt.ok());

    auto runGpuEval = [&](cynsm::Backend backend, cynsm::vk::VkInferMode mode) -> std::vector<float> {
        cynsm::vk::VkEvaluateInputs in{};
        in.width = frame.width;
        in.height = frame.height;
        in.shadowMapWidth = gf.smWidth;
        in.shadowMapHeight = gf.smHeight;
        in.worldPosDepthView = gf.posDepthImg.fullView();
        in.worldNormalView = gf.normalImg.fullView();
        in.pyramidArrayView = gf.pyramidArray.fullView();
        in.outputShadowView = gf.outShadowImg.fullView();
        in.overrideBackend = &backend;
        in.overrideInferMode = &mode;

        cynsm::Status evalSt = cynsm::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            gf.outShadowImg.recordTransition(
                cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            evalSt = vkSess.recordEvaluate(cmd, in);
        }).ok());
        REQUIRE(evalSt.ok());

        auto dl = cynsm::vk_test::downloadImageR32F(host, gf.outShadowImg, VK_IMAGE_LAYOUT_GENERAL);
        REQUIRE(dl.ok());
        return std::move(dl.value());
    };

    auto checkParity = [&](const char* label, const std::vector<float>& gpu, const std::vector<float>& ref,
                           float maeTol, float maxTol) {
        double sumAbs = 0.0;
        float maxAbs = 0.0f;
        for (size_t i = 0; i < nPix; ++i) {
            CHECK(std::isfinite(gpu[i]));
            const float d = std::abs(gpu[i] - ref[i]);
            sumAbs += d;
            maxAbs = std::max(maxAbs, d);
        }
        const double mae = sumAbs / static_cast<double>(nPix);
        MESSAGE("Parity [", std::string(label), "]: MAE=", mae, " maxAbs=", maxAbs);
        CHECK(mae < maeTol);
        CHECK(maxAbs < maxTol);
    };

    // Inline FP16 parity
    checkParity("InlineFp16", runGpuEval(bN, cynsm::vk::VkInferMode::InlineFp16), cpuNeuralFp32, 2e-3f, 2e-2f);

    // Inline BDA FP16 parity
    if (vkSess.supportsInferMode(cynsm::vk::VkInferMode::InlineBdaFp16)) {
        checkParity("InlineBdaFp16", runGpuEval(bN, cynsm::vk::VkInferMode::InlineBdaFp16), cpuNeuralFp32, 2e-3f, 2e-2f);
    }

    // Inline CoopVec + BDA CoopVec parity (RTX 3090 / VK_NV_cooperative_vector)
    if (vkSess.supportsInferMode(cynsm::vk::VkInferMode::InlineCoopVec)) {
        checkParity("InlineCoopVec", runGpuEval(bN, cynsm::vk::VkInferMode::InlineCoopVec), cpuNeuralFp32, 3e-3f, 3e-2f);
    }
    if (vkSess.supportsInferMode(cynsm::vk::VkInferMode::InlineBdaCoopVec)) {
        checkParity("InlineBdaCoopVec", runGpuEval(bN, cynsm::vk::VkInferMode::InlineBdaCoopVec), cpuNeuralFp32, 3e-3f, 3e-2f);
    }

    // Inline DP4a parity (INT8 quantization has slightly wider tolerance)
    if (vkSess.supportsInferMode(cynsm::vk::VkInferMode::InlineDp4a)) {
        checkParity("InlineDp4a", runGpuEval(bN, cynsm::vk::VkInferMode::InlineDp4a), cpuNeuralFp32, 2.5e-2f, 1.5e-1f);
    }

    // Batch CoopMat session parity (explicit CoopMat VkNetwork)
    if (caps.supportsCoopMat) {
        cynsm::vk::VkNsmSessionCreateInfo cmSci = sci;
        cmSci.inferMode = cynsm::vk::VkInferMode::BatchCoopMat;
        cmSci.networkInferBackend = cynnl::ExecutionBackend::GpuCoopMat;
        auto cmSessRes = cynsm::vk::VkNsmSession::create(host.ctx(), cmSci);
        REQUIRE(cmSessRes.ok());
        auto& cmSess = cmSessRes.value();
        REQUIRE(cmSess.updateLightDesc(frame.light).ok());
        REQUIRE(cmSess.uploadFromCpu(host.queue(), host.commandPool(), cpuSess.network(), cpuSess.normalization()).ok());

        cynsm::vk::VkEvaluateInputs in{};
        in.width = frame.width;
        in.height = frame.height;
        in.shadowMapWidth = gf.smWidth;
        in.shadowMapHeight = gf.smHeight;
        in.worldPosDepthView = gf.posDepthImg.fullView();
        in.worldNormalView = gf.normalImg.fullView();
        in.pyramidArrayView = gf.pyramidArray.fullView();
        in.outputShadowView = gf.outShadowImg.fullView();
        auto modeCm = cynsm::vk::VkInferMode::BatchCoopMat;
        in.overrideInferMode = &modeCm;

        cynsm::Status evalSt = cynsm::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            gf.outShadowImg.recordTransition(
                cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            evalSt = cmSess.recordEvaluate(cmd, in);
        }).ok());
        REQUIRE(evalSt.ok());
        auto dl = cynsm::vk_test::downloadImageR32F(host, gf.outShadowImg, VK_IMAGE_LAYOUT_GENERAL);
        REQUIRE(dl.ok());
        checkParity("BatchCoopMat", dl.value(), cpuNeuralFp32, 3e-3f, 3e-2f);
    }

    // Analytical fallback CPU vs GPU parity (Hard SM, PCF16, Analytical PCSS)
    checkParity("HardSM", runGpuEval(bHard, cynsm::vk::VkInferMode::InlineFp16), cpuHard, 1e-3f, 1.0f);
    checkParity("PCF16", runGpuEval(bPcf, cynsm::vk::VkInferMode::InlineFp16), cpuPcf16, 2e-3f, 1.0f);
    checkParity("AnalyticalPCSS", runGpuEval(bPcss, cynsm::vk::VkInferMode::InlineFp16), cpuPcss, 3e-3f, 1.0f);

    // 5. Verify CyNNL 0.4.0 recordInferImages support directly when supported by device
    if (caps.supportsStorageImageWriteWithoutFormat) {
        cynnl::NetworkConfig imgNetCfg{};
        imgNetCfg.encoding = cynnl::EncodingConfig::makeIdentity(4u);
        imgNetCfg.mlp.hiddenWidth = 16u;
        imgNetCfg.mlp.hiddenLayers = 2u;
        imgNetCfg.mlp.outputDim = 1u;
        imgNetCfg.mlp.outputActivation = cynnl::Activation::Sigmoid;
        imgNetCfg.loss = cynnl::LossType::External;

        auto cpuImgNet = cynnl::CpuNetwork::create(imgNetCfg);
        REQUIRE(cpuImgNet.ok());

        cynnl::vk::VkNetworkCreateInfo inci{};
        inci.config = imgNetCfg;
        inci.maxBatchSize = 64u * 64u;
        inci.enableTraining = false;
        inci.imageInference = true;
        auto vkImgNet = cynnl::vk::VkNetwork::create(host.ctx(), inci);
        REQUIRE(vkImgNet.ok());
        REQUIRE(vkImgNet.value().uploadFromCpu(host.queue(), host.commandPool(), cpuImgNet.value()).ok());

        std::vector<float> rgbaIn(64u * 64u * 4u, 0.25f);
        auto inImg = cynsm::vk::VkImageResource::create(
            host.ctx(), 64u, 64u, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        REQUIRE(inImg.ok());
        REQUIRE(cynsm::vk_test::uploadImage2D(host, inImg.value(), rgbaIn.data(), rgbaIn.size() * sizeof(float)).ok());

        auto outImg = cynsm::vk::VkImageResource::create(
            host.ctx(), 64u, 64u, VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        REQUIRE(outImg.ok());

        cynnl::vk::ImageInput imgInDesc{};
        imgInDesc.view = inImg.value().fullView();
        imgInDesc.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imgInDesc.firstInput = 0u;
        imgInDesc.channelCount = 4u;

        cynnl::vk::ImageInferInfo ii{};
        ii.extent = {64u, 64u};
        ii.inputs = std::span<const cynnl::vk::ImageInput>(&imgInDesc, 1u);
        ii.output.view = outImg.value().fullView();
        ii.output.layout = VK_IMAGE_LAYOUT_GENERAL;
        ii.output.firstOutput = 0u;
        ii.output.channelCount = 1u;

        cynsm::Status imgSt = cynsm::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            outImg.value().recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            imgSt = vkImgNet.value().recordInferImages(cmd, ii);
        }).ok());
        REQUIRE(imgSt.ok());

        auto gpuOut = cynsm::vk_test::downloadImageR32F(host, outImg.value(), VK_IMAGE_LAYOUT_GENERAL);
        REQUIRE(gpuOut.ok());
        std::vector<float> cpuRefOut(64u * 64u);
        REQUIRE(cpuImgNet.value().tryInfer(rgbaIn, cpuRefOut, 64u * 64u).ok());
        for (size_t i = 0; i < cpuRefOut.size(); ++i) {
            CHECK(std::abs(gpuOut.value()[i] - cpuRefOut[i]) < 5e-3f);
        }
    }

    CHECK(host.validationErrorCount() == 0u);
}
