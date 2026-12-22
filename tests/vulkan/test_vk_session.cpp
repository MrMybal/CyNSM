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

// Session of the small test network (Tiny), with its weights.
VkNsmSession makeNeuralSession(const cynnl::vk::HeadlessHost& host, const cynsm::RenderedFrame& f, VkInferMode mode) {
    cynsm::NsmConfig cfg{};
    cfg.preset = cynsm::Preset::Tiny;
    cfg.seed = 77ull;
    auto cpu = cynsm::CpuNsmSession::create(cfg);
    REQUIRE(cpu.ok());
    cynsm::vk::VkNsmSessionCreateInfo sci{};
    sci.config = cfg;
    sci.maxWidth = f.width;
    sci.maxHeight = f.height;
    sci.inferMode = mode;
    auto sess = VkNsmSession::create(host.ctx(), sci);
    REQUIRE(sess.ok());
    REQUIRE(sess.value().uploadFromCpu(host.queue(), host.commandPool(), cpu.value().network(),
                                       cpu.value().normalization()).ok());
    return std::move(sess.value());
}

std::vector<float> evaluateWith(const cynnl::vk::HeadlessHost& host, VkNsmSession& sess,
                                const cynsm::vk_test::GpuFrameResources& g, const cynsm::LightDesc& light,
                                Backend backend, VkInferMode mode = VkInferMode::Auto) {
    REQUIRE(sess.updateLightDesc(light).ok());
    auto out = evaluateFrame(host, sess, g, backend, mode);
    REQUIRE(out.ok());
    return std::move(out.value());
}

struct RecordedPass {
    int frameSlot = -1;                      // >= 0: beginFrame(frameSlot) first
    const cynsm::LightDesc* light = nullptr; // null: the light given before stays
};

// Records every pass, each into its own image, before the GPU starts the first one.
std::vector<std::vector<float>> recordTogether(const cynnl::vk::HeadlessHost& host, VkNsmSession& sess,
                                               const cynsm::vk_test::GpuFrameResources& g, Backend backend,
                                               VkInferMode mode, const std::vector<RecordedPass>& passes) {
    std::vector<cynsm::vk::VkImageResource> images;
    for (size_t i = 0; i < passes.size(); ++i) {
        auto img = cynsm::vk::VkImageResource::create(host.ctx(), g.width, g.height, VK_FORMAT_R32_SFLOAT,
                                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        REQUIRE(img.ok());
        images.push_back(std::move(img.value()));
    }
    cynsm::Status st = cynsm::Status::success();
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        for (size_t i = 0; i < passes.size() && st.ok(); ++i) {
            if (passes[i].frameSlot >= 0) sess.beginFrame(static_cast<uint32_t>(passes[i].frameSlot));
            if (passes[i].light != nullptr) st = sess.updateLightDesc(*passes[i].light);
            if (!st.ok()) return;
            images[i].recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            auto in = cynsm::vk_test::evaluateInputs(g);
            in.outputShadowView = images[i].fullView();
            in.overrideBackend = &backend;
            in.overrideInferMode = &mode;
            st = sess.recordEvaluate(cmd, in);
            host.ctx().barrierComputeToCompute(cmd); // the batch passes share their buffers
        }
    }).ok());
    REQUIRE(st.ok());
    std::vector<std::vector<float>> out;
    for (const auto& img : images) {
        auto dl = cynsm::vk_test::downloadImageR32F(host, img, VK_IMAGE_LAYOUT_GENERAL);
        REQUIRE(dl.ok());
        out.push_back(std::move(dl.value()));
    }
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

TEST_CASE("B2: a frame in flight keeps the light it was recorded with") {
    auto host = makeHost();
    const auto frame = renderSmallFrame();
    auto gpu = cynsm::vk_test::uploadRenderedFrame(*host, frame);
    REQUIRE(gpu.ok());
    auto sess = makeNeuralSession(*host, frame, VkInferMode::InlineFp16);
    REQUIRE(cynsm::vk_test::buildPyramid(*host, sess, gpu.value()).ok());

    const cynsm::LightDesc sun = frame.light;
    cynsm::LightDesc below = sun; // lights the scene from under the floor
    below.directionToLight = -sun.directionToLight;

    struct Path { Backend backend; VkInferMode mode; };
    for (const Path& p : {Path{Backend::HardShadowMap, VkInferMode::Auto}, Path{Backend::Neural, VkInferMode::InlineFp16},
                          Path{Backend::Neural, VkInferMode::BatchFp16}}) {
        CAPTURE(std::string(cynsm::backendName(p.backend)));
        CAPTURE(std::string(cynsm::vk::vkInferModeName(p.mode)));
        sess.beginFrame(0u);
        const auto refSun = evaluateWith(*host, sess, gpu.value(), sun, p.backend, p.mode);
        const auto refBelow = evaluateWith(*host, sess, gpu.value(), below, p.backend, p.mode);
        REQUIRE(compareImages(refSun, refBelow).mae > 0.1);

        // Three frames recorded before the GPU starts the first one. The last one gives no light: the
        // host only calls updateLightDesc when the light changes.
        const auto out = recordTogether(*host, sess, gpu.value(), p.backend, p.mode, {
            {0u, &sun}, {1u, &below}, {2u, nullptr}});
        CHECK(compareImages(out[0], refSun).maxAbs == 0.0f);
        CHECK(compareImages(out[1], refBelow).maxAbs == 0.0f);
        CHECK(compareImages(out[2], refBelow).maxAbs == 0.0f);
    }
    CHECK(host->validationErrorCount() == 0u);
}


TEST_CASE("O1: the buffers of the batch path exist only when it runs") {
    auto host = makeHost();
    const auto frame = renderSmallFrame();
    auto gpu = cynsm::vk_test::uploadRenderedFrame(*host, frame);
    REQUIRE(gpu.ok());

    constexpr uint64_t kPixels = 1920ull * 1080ull;
    constexpr uint64_t kBatchBytes = kPixels * (cynsm::kFeatureDim + 2u + 1u) * sizeof(float);
    auto allocated = [&] { return host->ctx().deviceMemoryStats().allocatedBytes; };

    cynsm::NsmConfig cfg{};
    cfg.preset = cynsm::Preset::Tiny;
    cfg.seed = 77ull;
    auto cpu = cynsm::CpuNsmSession::create(cfg);
    REQUIRE(cpu.ok());
    const auto ref = evaluateOnCpu(cpu.value(), frame, Backend::Neural);

    cynsm::vk::VkNsmSessionCreateInfo sci{};
    sci.config = cfg;
    sci.maxWidth = 1920u;
    sci.maxHeight = 1080u;
    sci.inferMode = VkInferMode::InlineFp16;

    uint64_t before = allocated();
    {
        auto made = VkNsmSession::create(host->ctx(), sci);
        REQUIRE(made.ok());
        auto& sess = made.value();
        const uint64_t inlineBytes = allocated() - before;
        MESSAGE("1080p inline session: ", inlineBytes / 1024u, " KiB");
        CHECK(inlineBytes < 8ull * 1024u * 1024u);

        // A host may still ask this session for the batch path: its buffers are made then, once.
        CHECK(sess.supportsInferMode(VkInferMode::BatchFp16));
        REQUIRE(sess.uploadFromCpu(host->queue(), host->commandPool(), cpu.value().network(),
                                   cpu.value().normalization()).ok());
        REQUIRE(cynsm::vk_test::buildPyramid(*host, sess, gpu.value()).ok());
        const auto inlineOut = evaluateWith(*host, sess, gpu.value(), frame.light, Backend::Neural, VkInferMode::InlineFp16);
        CHECK(allocated() - before == inlineBytes);
        const auto batchOut = evaluateWith(*host, sess, gpu.value(), frame.light, Backend::Neural, VkInferMode::BatchFp16);
        const uint64_t batchBytes = allocated() - before;
        CHECK(batchBytes >= inlineBytes + kBatchBytes);
        (void)evaluateWith(*host, sess, gpu.value(), frame.light, Backend::Neural, VkInferMode::BatchFp16);
        CHECK(allocated() - before == batchBytes);
        CHECK(compareImages(inlineOut, ref).maxAbs < 2e-2f);
        CHECK(compareImages(batchOut, ref).maxAbs < 2e-2f);
    }
    CHECK(allocated() == before);

    // A session made for the batch path has them from the start: running out of memory is a create error.
    sci.inferMode = VkInferMode::BatchFp16;
    auto batch = VkNsmSession::create(host->ctx(), sci);
    REQUIRE(batch.ok());
    CHECK(batch.value().resolvedInferMode() == VkInferMode::BatchFp16);
    CHECK(allocated() - before >= kBatchBytes);
    CHECK(host->validationErrorCount() == 0u);
}
