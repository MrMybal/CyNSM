// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynsm/core/cpu_session.hpp"
#include "cynsm/core/test_scene.hpp"
#include "cynsm/train/trainer.hpp"

#include <cmath>
#include <vector>

TEST_CASE("3D validation scene: zero NaN/Inf, anti-acne grazing ramp, and CPU training convergence vs PCF/PCSS") {
    cynsm::ShadowTestScene scene;

    // Render held-out hero test frame at 512^2 Shadow Map with 64 SPP RT GT
    cynsm::SceneRenderOptions valOpts{};
    valOpts.width = 96u;
    valOpts.height = 72u;
    valOpts.shadowMapRes = 512u;
    valOpts.cascadeCount = 2u;
    valOpts.lightAngularRadius = 0.042f;
    valOpts.rayTracedSpp = 64u;
    const auto valFrame = scene.render(cynsm::ShadowTestScene::heroCamera(), valOpts);
    const size_t nPix = static_cast<size_t>(valFrame.width) * valFrame.height;

    // Verify zero NaN/Inf in G-Buffer, shadow maps, and GT
    for (size_t i = 0; i < nPix; ++i) {
        CHECK(std::isfinite(valFrame.linearDepth[i]));
        CHECK(std::isfinite(valFrame.gtVisibility[i]));
        CHECK(valFrame.gtVisibility[i] >= 0.0f);
        CHECK(valFrame.gtVisibility[i] <= 1.0f);
    }

    // Build compact multi-view training set and train Tiny 2x16 on CPU using Split Forward/Backward
    cynsm::train::DatasetConfig dcfg{};
    dcfg.viewCount = 4u;
    dcfg.width = 64u;
    dcfg.height = 48u;
    dcfg.rayTracedSpp = 64u;
    auto dataset = cynsm::train::buildTrainingDataset(dcfg);
    REQUIRE(dataset.size() == 4u);

    cynsm::train::TrainConfig tcfg{};
    tcfg.nsm.preset = cynsm::Preset::Tiny;
    tcfg.nsm.learningRate = 6e-3f;
    tcfg.nsm.emaDecay = 0.96f;
    tcfg.backend = cynsm::train::TrainBackend::Cpu;
    tcfg.steps = 260u;
    tcfg.evalEvery = 130u;

    auto trainRes = cynsm::train::trainModel(tcfg, dataset, &valFrame);
    REQUIRE(trainRes.ok());
    const auto& tr = trainRes.value();

    // Training loss must drop substantially
    MESSAGE("CPU Tiny 2x16 loss: ", tr.initialLoss, " -> ", tr.finalLoss,
            " | valPSNR=", tr.valMetrics.psnrDb, " dB, MAE=", tr.valMetrics.mae,
            " | grazingAcneMAE=", tr.valMetrics.grazingAcneMae,
            " | contactMAE=", tr.valMetrics.contactMae);
    CHECK(tr.finalLoss < tr.initialLoss * 0.45);
    CHECK(std::isfinite(tr.finalLoss));

    // Compare against Hard SM, PCF 16-taps, and Analytical PCSS on the same held-out frame
    auto sessRes = cynsm::CpuNsmSession::fromModel(std::move(trainRes.value().model));
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    std::vector<float> outHard(nPix), outPcf(nPix), outPcss(nPix), outNeural(nPix);
    cynsm::Backend bHard = cynsm::Backend::HardShadowMap;
    cynsm::Backend bPcf = cynsm::Backend::Pcf16;
    cynsm::Backend bPcss = cynsm::Backend::AnalyticalPcss;
    cynsm::Backend bNeural = cynsm::Backend::Neural;

    REQUIRE(sess.evaluate(valFrame.gbufferView(), valFrame.light, valFrame.pyramids, outHard, nullptr, &bHard).ok());
    REQUIRE(sess.evaluate(valFrame.gbufferView(), valFrame.light, valFrame.pyramids, outPcf, nullptr, &bPcf).ok());
    REQUIRE(sess.evaluate(valFrame.gbufferView(), valFrame.light, valFrame.pyramids, outPcss, nullptr, &bPcss).ok());
    REQUIRE(sess.evaluate(valFrame.gbufferView(), valFrame.light, valFrame.pyramids, outNeural, nullptr, &bNeural).ok());

    for (float v : outNeural) {
        CHECK(std::isfinite(v));
        CHECK(v >= 0.0f);
        CHECK(v <= 1.0f);
    }

    const auto mHard = cynsm::computeQualityMetrics(outHard, valFrame.gtVisibility, valFrame);
    const auto mPcf = cynsm::computeQualityMetrics(outPcf, valFrame.gtVisibility, valFrame);
    const auto mPcss = cynsm::computeQualityMetrics(outPcss, valFrame.gtVisibility, valFrame);
    const auto mNeural = cynsm::computeQualityMetrics(outNeural, valFrame.gtVisibility, valFrame);

    MESSAGE("Hard SM:  PSNR=", mHard.psnrDb, " dB, MAE=", mHard.mae, ", PenumbraMAE=", mHard.penumbraMae);
    MESSAGE("PCF16:    PSNR=", mPcf.psnrDb, " dB, MAE=", mPcf.mae, ", PenumbraMAE=", mPcf.penumbraMae);
    MESSAGE("PCSS:     PSNR=", mPcss.psnrDb, " dB, MAE=", mPcss.mae, ", PenumbraMAE=", mPcss.penumbraMae);
    MESSAGE("CyNSM:    PSNR=", mNeural.psnrDb, " dB, MAE=", mNeural.mae, ", PenumbraMAE=", mNeural.penumbraMae,
            ", GrazingAcneMAE=", mNeural.grazingAcneMae);

    // Neural must beat Hard SM and PCF16 significantly, and exhibit near-zero shadow acne on grazing ramp
    CHECK(mNeural.psnrDb > mHard.psnrDb + 3.0);
    CHECK(mNeural.psnrDb > mPcf.psnrDb + 1.0);
    CHECK(mNeural.grazingAcneMae < 0.06);

    // Temporal stabilization on slight camera motion must remain finite and well-behaved
    cynsm::CameraDesc cam2 = cynsm::ShadowTestScene::heroCamera();
    cam2.position.x += 0.12f;
    valOpts.prevCamera = &valFrame.camera;
    valOpts.computeGroundTruth = false;
    const auto frame2 = scene.render(cam2, valOpts);

    sess.config().temporal.enabled = true;
    const auto hist = valFrame.historyView(outNeural);
    std::vector<float> outTemporal(nPix);
    REQUIRE(sess.evaluate(frame2.gbufferView(), frame2.light, frame2.pyramids, outTemporal, &hist, &bNeural).ok());
    for (float v : outTemporal) {
        CHECK(std::isfinite(v));
        CHECK(v >= 0.0f);
        CHECK(v <= 1.0f);
    }
}
