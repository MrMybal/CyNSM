// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// VkNsmSession: networks of every width, lights across frames, memory, units, atlases and cascades.

#include <doctest/doctest.h>

#include "cynsm/core/cpu_session.hpp"
#include "cynsm/vk/vk_session.hpp"
#include "vk_test_helpers.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using cynsm::Backend;
using cynsm::vk::VkInferMode;
using cynsm::vk::VkNsmSession;
using cynsm::vk_test::compareImages;
using cynsm::vk_test::evaluateFrame;

// The sessions below share most of their pipelines, which the driver takes seconds to compile.
std::unique_ptr<cynnl::vk::HeadlessHost> makeHost() {
    cynnl::vk::HeadlessHostOptions ho{};
    ho.pipelineCacheFile = CYNSM_TEST_PIPELINE_CACHE;
    auto res = cynnl::vk::HeadlessHost::create(ho);
    REQUIRE(res.ok());
    return std::move(res.value());
}

cynsm::RenderedFrame renderSmallFrame(uint32_t shadowMapRes = 256u,
                                      cynsm::LightType type = cynsm::LightType::DirectionalCsm) {
    cynsm::SceneRenderOptions ro{};
    ro.width = 80u;
    ro.height = 60u;
    ro.shadowMapRes = shadowMapRes;
    ro.lightType = type;
    ro.cascadeCount = (type == cynsm::LightType::DirectionalCsm) ? 2u : 1u;
    ro.computeGroundTruth = false;
    return cynsm::ShadowTestScene{}.render(cynsm::ShadowTestScene::heroCamera(), ro);
}

std::vector<float> evaluateOnCpu(const cynsm::CpuNsmSession& sess, const cynsm::RenderedFrame& f, Backend b) {
    std::vector<float> out(static_cast<size_t>(f.width) * f.height);
    REQUIRE(sess.evaluate(f.gbufferView(), f.light, f.pyramids, out, nullptr, &b).ok());
    return out;
}

} // namespace

TEST_CASE("B1: CoopVec evaluates networks of every width it accepts") {
    auto host = makeHost();
    if (!host->ctx().capabilities().supportsCoopVec) {
        MESSAGE("skipped: no cooperative vectors on ", host->ctx().capabilities().deviceName);
        return;
    }
    const auto frame = renderSmallFrame();
    auto gpu = cynsm::vk_test::uploadRenderedFrame(*host, frame);
    REQUIRE(gpu.ok());

    for (uint32_t width : {16u, 32u, 64u, 128u}) {
        cynsm::NsmConfig cfg{};
        cfg.preset = cynsm::Preset::Custom;
        cfg.hiddenWidth = width;
        cfg.hiddenLayers = 3u;
        cfg.seed = 77ull;
        auto cpu = cynsm::CpuNsmSession::create(cfg);
        REQUIRE(cpu.ok());
        const auto ref = evaluateOnCpu(cpu.value(), frame, Backend::Neural);

        for (VkInferMode mode : {VkInferMode::InlineCoopVec, VkInferMode::InlineBdaCoopVec}) {
            CAPTURE(width);
            CAPTURE(std::string(cynsm::vk::vkInferModeName(mode)));
            cynsm::vk::VkNsmSessionCreateInfo sci{};
            sci.config = cfg;
            sci.maxWidth = frame.width;
            sci.maxHeight = frame.height;
            sci.inferMode = mode;
            auto sess = VkNsmSession::create(host->ctx(), sci);
            REQUIRE(sess.ok());
            if (!sess.value().supportsInferMode(mode)) {
                CHECK(mode == VkInferMode::InlineBdaCoopVec); // device without buffer addresses
                continue;
            }
            REQUIRE(sess.value().updateLightDesc(frame.light).ok());
            REQUIRE(sess.value().uploadFromCpu(host->queue(), host->commandPool(), cpu.value().network(),
                                               cpu.value().normalization()).ok());
            REQUIRE(cynsm::vk_test::buildPyramid(*host, sess.value(), gpu.value()).ok());
            auto out = evaluateFrame(*host, sess.value(), gpu.value(), Backend::Neural, mode);
            REQUIRE(out.ok());
            const auto d = compareImages(out.value(), ref);
            MESSAGE("width ", width, " ", std::string(cynsm::vk::vkInferModeName(mode)), ": MAE=", d.mae,
                    " max=", d.maxAbs);
            CHECK(d.mae < 3e-3);
            CHECK(d.maxAbs < 3e-2f);
        }
    }
    CHECK(host->validationErrorCount() == 0u);
}
