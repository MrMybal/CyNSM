// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynsm/core/cpu_session.hpp"
#include "cynsm/core/test_scene.hpp"
#include "cynsm/train/trainer.hpp"
#include "cynsm/vk/vk_session.hpp"
#include "cynsm/vk/vk_trainer.hpp"
#include "vk_test_helpers.hpp"

#include <cmath>
#include <vector>

TEST_CASE("GPU Split Forward/Backward training and 512^2 / 1024^2 quality comparison + temporal stability") {
    cynnl::vk::HeadlessHostOptions ho{};
    auto hostRes = cynnl::vk::HeadlessHost::create(ho);
    REQUIRE(hostRes.ok());
    auto& host = *hostRes.value();

    // Build multi-view ray-traced soft-shadow training dataset
    cynsm::train::DatasetConfig dcfg{};
    dcfg.viewCount = 8u;
    dcfg.width = 96u;
    dcfg.height = 72u;
    dcfg.rayTracedSpp = 128u;
    auto dataset = cynsm::train::buildTrainingDataset(dcfg);
    REQUIRE(dataset.size() == 8u);

    // Train Balanced 2x32 on GPU using CyNNL 0.4.0 native Split Forward / Backward
    cynsm::train::TrainConfig tcfg{};
    tcfg.nsm.preset = cynsm::Preset::Balanced;
    tcfg.nsm.learningRate = 4e-3f;
    tcfg.backend = cynsm::train::TrainBackend::Gpu;
    tcfg.steps = 500u;
    tcfg.evalEvery = 250u;

    auto trRes = cynsm::train::trainModelGpuOnContext(
        host.ctx(), host.queue(), host.commandPool(), tcfg, dataset, nullptr);
    REQUIRE(trRes.ok());
    const auto& tr = trRes.value();
    MESSAGE("GPU Train (", tr.deviceName, "): loss ", tr.initialLoss, " -> ", tr.finalLoss,
            " in ", tr.elapsedSeconds, " s");
    CHECK(tr.finalLoss < tr.initialLoss * 0.35);

    // Evaluate on held-out hero scene at BOTH 512^2 and 1024^2 shadow map resolutions
    cynsm::ShadowTestScene scene;
    for (uint32_t smRes : {512u, 1024u}) {
        cynsm::SceneRenderOptions ro{};
        ro.width = 192u;
        ro.height = 144u;
        ro.shadowMapRes = smRes;
        ro.cascadeCount = 2u;
        ro.lightAngularRadius = 0.042f;
        ro.rayTracedSpp = 128u;
        const auto frame = scene.render(cynsm::ShadowTestScene::heroCamera(), ro);

        auto gfRes = cynsm::vk_test::uploadRenderedFrame(host, frame);
        REQUIRE(gfRes.ok());
        auto& gf = gfRes.value();

        cynsm::vk::VkNsmSessionCreateInfo sci{};
        sci.config = tr.model.config;
        sci.maxWidth = frame.width;
        sci.maxHeight = frame.height;
        auto sessRes = cynsm::vk::VkNsmSession::create(host.ctx(), sci);
        REQUIRE(sessRes.ok());
        auto& sess = sessRes.value();
        REQUIRE(sess.updateLightDesc(frame.light).ok());
        REQUIRE(sess.uploadFromCpu(host.queue(), host.commandPool(), tr.model.network, tr.model.normalization).ok());

        cynsm::Status pyrSt = cynsm::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            pyrSt = sess.recordBuildPyramid(cmd, gf.shadowMapArray.fullView(),
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            gf.pyramidArray, frame.light.cascadeCount);
        }).ok());
        REQUIRE(pyrSt.ok());

        auto runBackend = [&](cynsm::Backend b) -> cynsm::QualityMetrics {
            cynsm::vk::VkEvaluateInputs in{};
            in.width = frame.width;
            in.height = frame.height;
            in.shadowMapWidth = gf.smWidth;
            in.shadowMapHeight = gf.smHeight;
            in.worldPosDepthView = gf.posDepthImg.fullView();
            in.worldNormalView = gf.normalImg.fullView();
            in.pyramidArrayView = gf.pyramidArray.fullView();
            in.outputShadowView = gf.outShadowImg.fullView();
            in.overrideBackend = &b;

            cynsm::Status est = cynsm::Status::success();
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                gf.outShadowImg.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                est = sess.recordEvaluate(cmd, in);
            }).ok());
            REQUIRE(est.ok());
            auto dl = cynsm::vk_test::downloadImageR32F(host, gf.outShadowImg, VK_IMAGE_LAYOUT_GENERAL);
            REQUIRE(dl.ok());
            return cynsm::computeQualityMetrics(dl.value(), frame.gtVisibility, frame);
        };

        const auto mHard = runBackend(cynsm::Backend::HardShadowMap);
        const auto mPcf = runBackend(cynsm::Backend::Pcf16);
        const auto mPcss = runBackend(cynsm::Backend::AnalyticalPcss);
        const auto mNeural = runBackend(cynsm::Backend::Neural);

        MESSAGE("[SM ", smRes, "^2] HardSM PSNR=", mHard.psnrDb, " MAE=", mHard.mae,
                " | PCF16 PSNR=", mPcf.psnrDb, " MAE=", mPcf.mae,
                " | PCSS PSNR=", mPcss.psnrDb, " MAE=", mPcss.mae,
                " | CyNSM PSNR=", mNeural.psnrDb, " MAE=", mNeural.mae,
                " PenumbraMAE=", mNeural.penumbraMae,
                " ContactMAE=", mNeural.contactMae,
                " GrazingAcneMAE=", mNeural.grazingAcneMae);

        CHECK(mNeural.psnrDb > mHard.psnrDb + 4.0);
        CHECK(mNeural.psnrDb > mPcf.psnrDb + 2.5);
        CHECK(mNeural.grazingAcneMae < 0.04);
    }

    // GPU Temporal Stabilization test across moving camera
    {
        cynsm::SceneRenderOptions ro{};
        ro.width = 128u;
        ro.height = 96u;
        ro.shadowMapRes = 512u;
        ro.cascadeCount = 2u;
        ro.computeGroundTruth = false;

        const auto cam0 = cynsm::ShadowTestScene::heroCamera();
        auto cam1 = cam0;
        cam1.position.x += 0.10f;
        cam1.position.z -= 0.08f;

        const auto f0 = scene.render(cam0, ro);
        ro.prevCamera = &f0.camera;
        const auto f1 = scene.render(cam1, ro);

        auto g0Res = cynsm::vk_test::uploadRenderedFrame(host, f0);
        auto g1Res = cynsm::vk_test::uploadRenderedFrame(host, f1);
        REQUIRE(g0Res.ok());
        REQUIRE(g1Res.ok());
        auto& g0 = g0Res.value();
        auto& g1 = g1Res.value();

        cynsm::vk::VkNsmSessionCreateInfo sci{};
        sci.config = tr.model.config;
        sci.config.temporal.enabled = true;
        sci.maxWidth = f0.width;
        sci.maxHeight = f0.height;
        auto sessRes = cynsm::vk::VkNsmSession::create(host.ctx(), sci);
        REQUIRE(sessRes.ok());
        auto& sess = sessRes.value();
        REQUIRE(sess.updateLightDesc(f0.light).ok());
        REQUIRE(sess.uploadFromCpu(host.queue(), host.commandPool(), tr.model.network, tr.model.normalization).ok());

        auto tempOut = cynsm::vk::VkImageResource::create(
            host.ctx(), f1.width, f1.height, VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        REQUIRE(tempOut.ok());

        cynsm::Status stAll = cynsm::Status::success();
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            stAll = sess.recordBuildPyramid(cmd, g0.shadowMapArray.fullView(),
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, g0.pyramidArray, f0.light.cascadeCount);
            if (!stAll.ok()) return;
            stAll = sess.recordBuildPyramid(cmd, g1.shadowMapArray.fullView(),
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, g1.pyramidArray, f1.light.cascadeCount);
            if (!stAll.ok()) return;

            g0.outShadowImg.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            g1.outShadowImg.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            tempOut.value().recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

            cynsm::vk::VkEvaluateInputs in0{f0.width, f0.height, g0.smWidth, g0.smHeight,
                g0.posDepthImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                g0.normalImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                g0.pyramidArray.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                g0.outShadowImg.fullView(), VK_IMAGE_LAYOUT_GENERAL};
            stAll = sess.recordEvaluate(cmd, in0);
            if (!stAll.ok()) return;

            cynsm::vk::VkEvaluateInputs in1{f1.width, f1.height, g1.smWidth, g1.smHeight,
                g1.posDepthImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                g1.normalImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                g1.pyramidArray.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                g1.outShadowImg.fullView(), VK_IMAGE_LAYOUT_GENERAL};
            stAll = sess.recordEvaluate(cmd, in1);
            if (!stAll.ok()) return;

            g0.outShadowImg.recordTransition(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            g1.outShadowImg.recordTransition(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            cynsm::vk::VkTemporalInputs ti{};
            ti.width = f1.width;
            ti.height = f1.height;
            ti.currShadowView = g1.outShadowImg.fullView();
            ti.prevShadowView = g0.outShadowImg.fullView();
            ti.currPosDepthView = g1.posDepthImg.fullView();
            ti.prevPosDepthView = g0.posDepthImg.fullView();
            ti.currNormalView = g1.normalImg.fullView();
            ti.prevNormalView = g0.normalImg.fullView();
            ti.motionVectorsView = g1.motionImg.fullView();
            ti.outShadowView = tempOut.value().fullView();
            stAll = sess.recordTemporal(cmd, ti);
        }).ok());
        REQUIRE(stAll.ok());

        auto dlTemp = cynsm::vk_test::downloadImageR32F(host, tempOut.value(), VK_IMAGE_LAYOUT_GENERAL);
        REQUIRE(dlTemp.ok());
        for (float v : dlTemp.value()) {
            CHECK(std::isfinite(v));
            CHECK(v >= 0.0f);
            CHECK(v <= 1.0f);
        }
    }

    CHECK(host.validationErrorCount() == 0u);
}
