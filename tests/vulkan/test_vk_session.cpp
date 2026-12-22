// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// VkNsmSession: networks of every width, lights across frames, memory, units, atlases and cascades.

#include <doctest/doctest.h>

#include "cynsm/core/cpu_session.hpp"
#include "cynsm/vk/vk_session.hpp"
#include "../frame_variants.hpp"
#include "vk_test_helpers.hpp"

#include <algorithm>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using cynsm::Backend;
using cynsm::test::renderSmallFrame;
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

// Every way the GPU evaluates a frame, except the CoopVec ones: they share nsm_eval_inline.slang.
struct Path {
    Backend backend;
    VkInferMode mode;
};
constexpr Path kPaths[] = {
    {Backend::HardShadowMap, VkInferMode::Auto}, {Backend::Pcf16, VkInferMode::Auto},
    {Backend::AnalyticalPcss, VkInferMode::Auto}, {Backend::Neural, VkInferMode::InlineFp16},
    {Backend::Neural, VkInferMode::InlineDp4a}, {Backend::Neural, VkInferMode::BatchFp16}};

// The frame through every path of kPaths; empty for a path the device does not have.
std::vector<std::vector<float>> evaluateEveryPath(const cynnl::vk::HeadlessHost& host, const cynsm::RenderedFrame& f) {
    auto gpu = cynsm::vk_test::uploadRenderedFrame(host, f);
    REQUIRE(gpu.ok());
    std::vector<std::vector<float>> out;
    for (VkInferMode made : {VkInferMode::InlineFp16, VkInferMode::InlineDp4a}) {
        auto sess = makeNeuralSession(host, f, made);
        REQUIRE(cynsm::vk_test::buildPyramid(host, sess, gpu.value()).ok());
        for (const Path& p : kPaths) {
            if ((p.mode == VkInferMode::InlineDp4a) != (made == VkInferMode::InlineDp4a)) continue;
            out.push_back(sess.supportsInferMode(p.mode) ? evaluateWith(host, sess, gpu.value(), f.light, p.backend, p.mode)
                                                         : std::vector<float>{});
        }
    }
    std::rotate(out.begin() + 4, out.end() - 1, out.end()); // back in the order of kPaths
    return out;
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
        for (const auto& img : images) img.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        for (size_t i = 0; i < passes.size() && st.ok(); ++i) {
            if (passes[i].frameSlot >= 0) sess.beginFrame(static_cast<uint32_t>(passes[i].frameSlot));
            if (passes[i].light != nullptr) st = sess.updateLightDesc(*passes[i].light);
            if (!st.ok()) return;
            auto in = cynsm::vk_test::evaluateInputs(g);
            in.outputShadowView = images[i].fullView();
            in.overrideBackend = &backend;
            in.overrideInferMode = &mode;
            st = sess.recordEvaluate(cmd, in);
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


TEST_CASE("B3: each pass of a frame reads the light given before it") {
    auto host = makeHost();
    const auto frame = renderSmallFrame();
    auto gpu = cynsm::vk_test::uploadRenderedFrame(*host, frame);
    REQUIRE(gpu.ok());
    const cynsm::LightDesc sun = frame.light;
    cynsm::LightDesc below = sun;
    below.directionToLight = -sun.directionToLight;

    for (bool callsBeginFrame : {true, false}) {
        CAPTURE(callsBeginFrame);
        auto sess = makeNeuralSession(*host, frame, VkInferMode::InlineFp16);
        REQUIRE(cynsm::vk_test::buildPyramid(*host, sess, gpu.value()).ok());
        const int slot = callsBeginFrame ? 0 : -1;
        for (const Path& p : {Path{Backend::HardShadowMap, VkInferMode::Auto}, Path{Backend::Neural, VkInferMode::InlineFp16},
                              Path{Backend::Neural, VkInferMode::BatchFp16}}) {
            CAPTURE(std::string(cynsm::backendName(p.backend)));
            CAPTURE(std::string(cynsm::vk::vkInferModeName(p.mode)));
            if (callsBeginFrame) sess.beginFrame(0u);
            const auto refSun = evaluateWith(*host, sess, gpu.value(), sun, p.backend, p.mode);
            const auto refBelow = evaluateWith(*host, sess, gpu.value(), below, p.backend, p.mode);

            const auto two = recordTogether(*host, sess, gpu.value(), p.backend, p.mode, {
                {slot, &sun}, {-1, &below}, {-1, &sun}, {-1, nullptr}});
            CHECK(compareImages(two[0], refSun).maxAbs == 0.0f);
            CHECK(compareImages(two[1], refBelow).maxAbs == 0.0f);
            CHECK(compareImages(two[2], refSun).maxAbs == 0.0f);
            CHECK(compareImages(two[3], refSun).maxAbs == 0.0f);

            // More lights than the session has made room for
            std::vector<RecordedPass> passes{{slot, &sun}};
            while (passes.size() < 40u) passes.push_back({-1, passes.size() % 3u == 0u ? &sun : &below});
            const auto many = recordTogether(*host, sess, gpu.value(), p.backend, p.mode, passes);
            uint32_t wrong = 0u;
            for (size_t i = 0; i < passes.size(); ++i) {
                wrong += compareImages(many[i], passes[i].light == &sun ? refSun : refBelow).maxAbs != 0.0f;
            }
            CHECK(wrong == 0u);
        }
    }
    CHECK(host->validationErrorCount() == 0u);
}

TEST_CASE("B3: lights that change forever do not take more memory") {
    auto host = makeHost();
    const auto frame = renderSmallFrame();
    auto gpu = cynsm::vk_test::uploadRenderedFrame(*host, frame);
    REQUIRE(gpu.ok());
    for (bool callsBeginFrame : {true, false}) {
        CAPTURE(callsBeginFrame);
        auto sess = makeNeuralSession(*host, frame, VkInferMode::InlineFp16);
        REQUIRE(cynsm::vk_test::buildPyramid(*host, sess, gpu.value()).ok());
        auto runFrames = [&](uint32_t frames) {
            for (uint32_t f = 0u; f < frames; ++f) {
                std::vector<RecordedPass> passes(20u, RecordedPass{-1, &frame.light});
                if (callsBeginFrame) passes[0].frameSlot = static_cast<int>(f % 3u);
                (void)recordTogether(*host, sess, gpu.value(), Backend::HardShadowMap, VkInferMode::Auto, passes);
            }
            return host->ctx().deviceMemoryStats().allocatedBytes;
        };
        const uint64_t warm = runFrames(12u);
        CHECK(runFrames(24u) == warm);
    }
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

TEST_CASE("A1: the GPU gives a host in other units the shadows of a host in meters") {
    auto host = makeHost();
    for (auto type : {cynsm::LightType::DirectionalCsm, cynsm::LightType::SpotPerspective}) {
        const auto meters = renderSmallFrame(256u, type);
        const auto ref = evaluateEveryPath(*host, meters);
        for (float unitsPerMeter : {128.0f, 100.0f}) {
            const auto out = evaluateEveryPath(*host, cynsm::test::inUnits(meters, unitsPerMeter));
            for (size_t i = 0; i < std::size(kPaths); ++i) {
                if (ref[i].empty()) continue;
                CAPTURE(static_cast<uint32_t>(type));
                CAPTURE(unitsPerMeter);
                CAPTURE(std::string(cynsm::backendName(kPaths[i].backend)));
                CAPTURE(std::string(cynsm::vk::vkInferModeName(kPaths[i].mode)));
                // 128 units per meter scale without rounding: the result is the same to the bit.
                CHECK(compareImages(out[i], ref[i]).mae <= (unitsPerMeter == 128.0f ? 0.0 : 5e-4));
            }
        }
    }
    CHECK(host->validationErrorCount() == 0u);
}

TEST_CASE("A1: the temporal pass on the GPU keeps the same history in every unit") {
    auto host = makeHost();
    auto light = renderSmallFrame(64u).light;
    for (float unitsPerMeter : {1.0f, 100.0f}) {
        CAPTURE(unitsPerMeter);
        const cynsm::test::CloseUp c(unitsPerMeter);
        auto upload = [&](VkFormat format, const std::vector<float>& texels) {
            auto img = cynsm::vk::VkImageResource::create(host->ctx(), c.kSize, c.kSize, format,
                                                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            REQUIRE(img.ok());
            REQUIRE(cynsm::vk_test::uploadImage2D(*host, img.value(), texels.data(), texels.size() * sizeof(float)).ok());
            return std::move(img.value());
        };
        auto rgba = [&](float x, float y, float z, float w) {
            std::vector<float> texels;
            for (size_t i = 0; i < c.depth.size(); ++i) texels.insert(texels.end(), {x, y, z, w});
            return upload(VK_FORMAT_R32G32B32A32_SFLOAT, texels);
        };
        const auto shadow = upload(VK_FORMAT_R32_SFLOAT, c.shadow);
        const auto prevShadow = upload(VK_FORMAT_R32_SFLOAT, c.prevShadow);
        const auto pos = rgba(0.0f, 0.0f, 0.0f, c.depth[0]);
        const auto prevPos = rgba(0.0f, 0.0f, 0.0f, c.prevDepth[0]);
        const auto normal = rgba(0.0f, 1.0f, 0.0f, 0.0f);
        const auto motion = upload(VK_FORMAT_R32G32_SFLOAT, std::vector<float>(c.depth.size() * 2u, 0.0f));
        auto out = cynsm::vk::VkImageResource::create(host->ctx(), c.kSize, c.kSize, VK_FORMAT_R32_SFLOAT,
                                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        REQUIRE(out.ok());

        cynsm::vk::VkNsmSessionCreateInfo sci{};
        sci.config.preset = cynsm::Preset::Tiny;
        sci.config.temporal = c.config;
        sci.inferMode = VkInferMode::InlineFp16;
        auto sess = VkNsmSession::create(host->ctx(), sci);
        REQUIRE(sess.ok());
        light.unitsPerMeter = unitsPerMeter;
        REQUIRE(sess.value().updateLightDesc(light).ok());
        cynsm::vk::VkTemporalInputs in{};
        in.width = c.kSize;
        in.height = c.kSize;
        in.currShadowView = shadow.fullView();
        in.prevShadowView = prevShadow.fullView();
        in.currPosDepthView = pos.fullView();
        in.prevPosDepthView = prevPos.fullView();
        in.currNormalView = normal.fullView();
        in.prevNormalView = normal.fullView();
        in.motionVectorsView = motion.fullView();
        in.outShadowView = out.value().fullView();
        cynsm::Status st = cynsm::Status::success();
        REQUIRE(host->submitAndWait([&](VkCommandBuffer cmd) {
            out.value().recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            st = sess.value().recordTemporal(cmd, in);
        }).ok());
        REQUIRE(st.ok());
        auto vis = cynsm::vk_test::downloadImageR32F(*host, out.value(), VK_IMAGE_LAYOUT_GENERAL);
        REQUIRE(vis.ok());
        CHECK(compareImages(vis.value(), std::vector<float>(c.depth.size(), c.expected())).maxAbs < 1e-6f);
    }
    CHECK(host->validationErrorCount() == 0u);
}

TEST_CASE("B4: the shadows of a scene are the same in an atlas on the GPU") {
    auto host = makeHost();
    const cynsm::RenderedFrame frames[] = {
        cynsm::test::renderWholeMap(), renderSmallFrame(128u, cynsm::LightType::DirectionalCsm, 4u),
        renderSmallFrame(128u, cynsm::LightType::SpotPerspective)};
    for (const auto& frame : frames) {
        const auto ref = evaluateEveryPath(*host, frame);
        const auto out = evaluateEveryPath(*host, cynsm::test::inAtlas(frame));
        for (size_t i = 0; i < std::size(kPaths); ++i) {
            if (ref[i].empty()) continue;
            CAPTURE(&frame - frames);
            CAPTURE(std::string(cynsm::backendName(kPaths[i].backend)));
            CAPTURE(std::string(cynsm::vk::vkInferModeName(kPaths[i].mode)));
            CHECK(compareImages(out[i], ref[i]).mae < 1e-4);
        }
    }
    CHECK(host->validationErrorCount() == 0u);
}

TEST_CASE("B5: the GPU builds the pyramid of the CPU, odd sizes included") {
    auto host = makeHost();
    for (uint32_t res : {128u, 129u, 183u}) {
        CAPTURE(res);
        // Holes of every depth in the map, its last row and column included
        auto frame = cynsm::test::renderWholeMap(res);
        for (size_t i = 0; i < frame.shadowMaps[0].size(); ++i) {
            if (i % 7u == 3u || i % res == res - 1u) frame.shadowMaps[0][i] = static_cast<float>(i % 97u) / 97.0f;
        }
        REQUIRE(frame.pyramids[0].build(frame.shadowMaps[0], res, res).ok());
        auto gpu = cynsm::vk_test::uploadRenderedFrame(*host, frame);
        REQUIRE(gpu.ok());
        auto sess = makeNeuralSession(*host, frame, VkInferMode::InlineFp16);
        REQUIRE(cynsm::vk_test::buildPyramid(*host, sess, gpu.value()).ok());
        for (uint32_t mip = 0u; mip < cynsm::kPyramidLevels; ++mip) {
            CAPTURE(mip);
            auto texels = cynsm::vk_test::downloadPyramidLevel(*host, gpu.value(), mip);
            REQUIRE(texels.ok());
            const auto level = frame.pyramids[0].levelData(mip);
            const std::span<const float> ref(&level[0].zMin, level.size() * 4u);
            CHECK(compareImages(texels.value(), ref).maxAbs < 1e-6f);
        }
    }
    CHECK(host->validationErrorCount() == 0u);
}

TEST_CASE("B6: on the GPU a pixel out of its cascade gets the shadows of the next one") {
    auto host = makeHost();
    for (uint32_t tight : {0u, 1u}) {
        const cynsm::test::TightCascade t(tight);
        const auto out = evaluateEveryPath(*host, t.frame);
        const auto expected = evaluateEveryPath(*host, t.other);
        for (size_t p = 0; p < std::size(kPaths); ++p) {
            CAPTURE(tight);
            CAPTURE(std::string(cynsm::backendName(kPaths[p].backend)));
            CAPTURE(std::string(cynsm::vk::vkInferModeName(kPaths[p].mode)));
            uint32_t wrong = 0u;
            for (size_t i = 0; i < out[p].size(); ++i) wrong += t.outOfTight[i] != 0u && out[p][i] != expected[p][i];
            CHECK(wrong == 0u);
        }
    }

    const auto past = cynsm::test::renderPastLastCascade();
    const auto out = evaluateEveryPath(*host, past);
    for (size_t p = 0; p < std::size(kPaths); ++p) {
        CAPTURE(std::string(cynsm::backendName(kPaths[p].backend)));
        uint32_t wrong = 0u;
        for (size_t i = 0; i < out[p].size(); ++i) {
            if (std::abs(past.worldPos[i].x) <= 0.5f && std::abs(past.worldPos[i].y) <= 0.5f) continue;
            wrong += out[p][i] != (((i / past.width) % 2u == 1u) ? 0.0f : 1.0f);
        }
        CHECK(wrong == 0u);
    }
    CHECK(host->validationErrorCount() == 0u);
}

TEST_CASE("B7: on the GPU a spot light lights nothing out of its cone") {
    auto host = makeHost();
    const cynsm::test::SpotCone c;
    const auto out = evaluateEveryPath(*host, c.frame);
    const auto noCone = evaluateEveryPath(*host, c.withoutCone);
    for (size_t p = 0; p < std::size(kPaths); ++p) {
        CAPTURE(std::string(cynsm::backendName(kPaths[p].backend)));
        CAPTURE(std::string(cynsm::vk::vkInferModeName(kPaths[p].mode)));
        CHECK(c.countWrong(out[p], noCone[p]) == 0u);
    }
    CHECK(host->validationErrorCount() == 0u);
}
