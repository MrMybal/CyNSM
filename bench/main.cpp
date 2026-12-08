// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/format.hpp"
#include "cynsm/core/test_scene.hpp"
#include "cynsm/train/trainer.hpp"
#include "cynsm/version.hpp"
#include "cynsm/vk/vk_session.hpp"
#include "cynsm/vk/vk_trainer.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace cynsm;
using namespace cynsm::vk;

void printUsage() {
    std::cout
        << "cynsm-bench v" << kVersionString << " - Cy Neural Shadow Map Vulkan Benchmark & Visual Dumper\n"
        << "Usage: cynsm-bench [options]\n"
        << "  --device <substr>        Select Vulkan GPU by substring (e.g. RTX, AMD)\n"
        << "  --iters <N>              Timed iterations per configuration (default: 40)\n"
        << "  --sm-res <N>             Shadow map resolution (default: 512)\n"
        << "  --dump-images <dir>      Dump .ppm comparison images (gt_rt_soft, hard_sm, pcf16, pcss, cynsm_neural, error_heatmap)\n"
        << "  --dump-width <W>         Image dump width (default: 512, height = 3*W/4)\n"
        << "  --model <path.cynsm>     Load trained .cynsm model for dumps (else trains Balanced 2x32 on GPU)\n"
        << "  --train-steps <N>        GPU training steps when no --model given (default: 1000)\n"
        << "  --skip-perf              Skip 1080p/1440p perf matrix (dump images only)\n"
        << "  --help                   Show help\n";
}

Status uploadImageData(const cynnl::vk::HeadlessHost& host,
                       const VkImageResource& img,
                       const void* data,
                       VkDeviceSize bytes,
                       uint32_t layers = 1u) {
    auto stage = cynnl::vk::GpuBuffer::create(
        host.ctx(), bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) return stage.status();
    if (auto st = stage.value().uploadHost(data, bytes); !st.ok()) return st;
    return host.submitAndWait([&](VkCommandBuffer cmd) {
        img.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, layers};
        r.imageExtent = {img.width(), img.height(), 1u};
        host.ctx().table().vkCmdCopyBufferToImage(
            cmd, stage.value().handle(), img.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &r);
        img.recordTransition(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
}

Result<std::vector<float>> downloadImageR32F(const cynnl::vk::HeadlessHost& host,
                                             const VkImageResource& img) {
    const size_t n = size_t(img.width()) * img.height();
    const VkDeviceSize bytes = n * sizeof(float);
    auto stage = cynnl::vk::GpuBuffer::create(
        host.ctx(), bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) return stage.status();
    auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
        img.recordTransition(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        r.imageExtent = {img.width(), img.height(), 1u};
        host.ctx().table().vkCmdCopyImageToBuffer(
            cmd, img.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage.value().handle(), 1u, &r);
        host.ctx().barrierToHost(cmd);
    });
    if (!st.ok()) return st;
    std::vector<float> out(n);
    if (auto ds = stage.value().downloadHost(out.data(), bytes); !ds.ok()) return ds;
    return out;
}

struct PerfSample {
    double pyramidMs = 0.0;
    double evalMs = 0.0;
    double totalMs = 0.0;
    bool supported = false;
};

PerfSample benchmarkConfig(const cynnl::vk::HeadlessHost& host,
                           uint32_t width,
                           uint32_t height,
                           uint32_t smRes,
                           uint32_t cascades,
                           const LightDesc& light,
                           const VkImageResource& posDepth,
                           const VkImageResource& normal,
                           const VkImageResource& smArray,
                           const VkImageResource& pyrArray,
                           const VkImageResource& outImg,
                           Preset preset,
                           Backend backend,
                           VkInferMode inferMode,
                           cynnl::ExecutionBackend netBackend,
                           uint32_t iters) {
    PerfSample result{};
    NsmConfig cfg{};
    cfg.preset = preset;
    cfg.backend = backend;
    applyPresetDefaults(cfg);

    VkNsmSessionCreateInfo sci{};
    sci.config = cfg;
    sci.maxWidth = width;
    sci.maxHeight = height;
    sci.inferMode = inferMode;
    sci.networkInferBackend = netBackend;
    sci.enableBdaInline = (inferMode == VkInferMode::InlineBdaFp16 || inferMode == VkInferMode::InlineBdaCoopVec);

    auto sessRes = VkNsmSession::create(host.ctx(), sci);
    if (!sessRes.ok()) {
        return result;
    }
    auto& sess = sessRes.value();
    if (backend == Backend::Neural && !sess.supportsInferMode(inferMode)) {
        return result;
    }
    if (backend == Backend::Neural && inferMode == VkInferMode::BatchCoopMat &&
        sess.network().activeInferBackend() != cynnl::ExecutionBackend::GpuCoopMat) {
        return result;
    }

    auto cpuNet = cynnl::CpuNetwork::create(makeNetworkConfig(cfg));
    if (!cpuNet.ok()) return result;
    if (!sess.updateLightDesc(light).ok()) return result;
    if (!sess.uploadFromCpu(host.queue(), host.commandPool(), cpuNet.value(), FeatureNormalization{}).ok()) {
        return result;
    }

    auto profRes = cynnl::vk::VkTimestampProfiler::create(host.ctx(), 8u);
    if (!profRes.ok()) return result;
    auto& prof = profRes.value();

    VkEvaluateInputs ein{};
    ein.width = width;
    ein.height = height;
    ein.shadowMapWidth = smRes;
    ein.shadowMapHeight = smRes;
    ein.worldPosDepthView = posDepth.fullView();
    ein.worldNormalView = normal.fullView();
    ein.pyramidArrayView = pyrArray.fullView();
    ein.outputShadowView = outImg.fullView();
    ein.overrideBackend = &backend;
    ein.overrideInferMode = &inferMode;

    // For fast GPUs (iters > 4), batch warmup + timed dispatches in one submission to keep P0 boost clocks.
    // For low-CU iGPUs (iters <= 4), submit 1 iteration per fence so heavy 1440p dispatches stay below Windows TDR.
    const uint32_t timed = std::max(iters, 1u);
    if (timed <= 4u) {
        auto runOne = [&](double& outPyr, double& outEval) -> bool {
            auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
                prof.reset(cmd, 4u);
                outImg.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                (void)sess.recordBuildPyramid(cmd, smArray.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                              pyrArray, cascades);
                prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                (void)sess.recordEvaluate(cmd, ein);
                prof.writeTimestamp(cmd, 2u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
            });
            if (!st.ok()) return false;
            auto ticks = prof.readResults(3u);
            if (!ticks.ok()) return false;
            outPyr = prof.ticksToMs(ticks.value()[0], ticks.value()[1]);
            outEval = prof.ticksToMs(ticks.value()[1], ticks.value()[2]);
            return true;
        };
        double p0 = 0.0, e0 = 0.0;
        if (!runOne(p0, e0)) return result; // 1 warmup
        std::vector<double> pTimes, eTimes;
        for (uint32_t it = 0u; it < timed; ++it) {
            if (!runOne(p0, e0)) return result;
            pTimes.push_back(p0);
            eTimes.push_back(e0);
        }
        std::sort(pTimes.begin(), pTimes.end());
        std::sort(eTimes.begin(), eTimes.end());
        result.pyramidMs = pTimes[pTimes.size() / 2u];
        result.evalMs = eTimes[eTimes.size() / 2u];
        result.totalMs = result.pyramidMs + result.evalMs;
        result.supported = true;
        return result;
    }

    const uint32_t warmup = 6u;
    auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
        prof.reset(cmd, 6u);
        outImg.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

        for (uint32_t w = 0u; w < warmup; ++w) {
            (void)sess.recordBuildPyramid(cmd, smArray.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          pyrArray, cascades);
            (void)sess.recordEvaluate(cmd, ein);
            host.ctx().barrierComputeToCompute(cmd);
        }

        // Time pyramid build over `timed` iterations
        prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        for (uint32_t it = 0u; it < timed; ++it) {
            (void)sess.recordBuildPyramid(cmd, smArray.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          pyrArray, cascades);
            host.ctx().barrierComputeToCompute(cmd);
        }
        prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

        // Time shadow evaluation over `timed` iterations
        prof.writeTimestamp(cmd, 2u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        for (uint32_t it = 0u; it < timed; ++it) {
            (void)sess.recordEvaluate(cmd, ein);
            host.ctx().barrierComputeToCompute(cmd);
        }
        prof.writeTimestamp(cmd, 3u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
    });
    if (!st.ok()) return result;

    auto ticks = prof.readResults(4u);
    if (!ticks.ok()) return result;
    result.pyramidMs = prof.ticksToMs(ticks.value()[0], ticks.value()[1]) / static_cast<double>(timed);
    result.evalMs = prof.ticksToMs(ticks.value()[2], ticks.value()[3]) / static_cast<double>(timed);
    result.totalMs = result.pyramidMs + result.evalMs;
    result.supported = true;
    return result;
}

} // namespace

int main(int argc, char** argv) {
    std::string deviceFilter;
    std::string dumpDir;
    std::string modelPath;
    uint32_t iters = 40u;
    uint32_t smRes = 512u;
    uint32_t dumpWidth = 512u;
    uint32_t trainSteps = 1000u;
    bool skipPerf = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto nextVal = [&](const char* f) -> std::string_view {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << f << "\n"; std::exit(2); }
            return std::string_view(argv[++i]);
        };
        if (arg == "--help" || arg == "-h") { printUsage(); return 0; }
        else if (arg == "--device") deviceFilter = std::string(nextVal("--device"));
        else if (arg == "--iters") iters = static_cast<uint32_t>(std::stoul(std::string(nextVal("--iters"))));
        else if (arg == "--sm-res") smRes = static_cast<uint32_t>(std::stoul(std::string(nextVal("--sm-res"))));
        else if (arg == "--dump-images") dumpDir = std::string(nextVal("--dump-images"));
        else if (arg == "--dump-width") dumpWidth = static_cast<uint32_t>(std::stoul(std::string(nextVal("--dump-width"))));
        else if (arg == "--model") modelPath = std::string(nextVal("--model"));
        else if (arg == "--train-steps") trainSteps = static_cast<uint32_t>(std::stoul(std::string(nextVal("--train-steps"))));
        else if (arg == "--skip-perf") skipPerf = true;
        else { std::cerr << "Unknown arg: " << arg << "\n"; printUsage(); return 2; }
    }

    cynnl::vk::HeadlessHostOptions ho{};
    ho.deviceNameFilter = deviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(ho);
    if (!hostRes.ok()) {
        std::cerr << "Failed to init Vulkan device: " << hostRes.status().message << "\n";
        return 1;
    }
    auto& host = *hostRes.value();
    const auto& caps = host.ctx().capabilities();

    std::cout << "========================================================================\n"
              << "CyNSM Benchmark v" << kVersionString << " | GPU: " << caps.deviceName << "\n"
              << "  Capabilities: FP16=" << caps.supportsFp16
              << " DP4a=" << caps.supportsDp4a
              << " CoopMat=" << caps.supportsCoopMat
              << " CoopVec=" << caps.supportsCoopVec
              << " BDA=" << caps.supportsBufferDeviceAddress << "\n"
              << "========================================================================\n";

    ShadowTestScene scene;

    // -----------------------------------------------------------------------
    // 1. 1080p & 1440p Performance Benchmark Matrix
    // -----------------------------------------------------------------------
    if (!skipPerf) {
        const std::pair<uint32_t, uint32_t> resolutions[2] = {{1920u, 1080u}, {2560u, 1440u}};
        for (const auto& [W, H] : resolutions) {
            std::cout << "\n--- Resolution: " << W << "x" << H << " (CSM 2 cascades, SM "
                      << smRes << "x" << smRes << ", median of " << iters << " iters) ---\n";

            // Render a 256x144 source frame and tile/upsample its G-Buffer to WxH for realistic workload
            SceneRenderOptions ro{};
            ro.width = 256u;
            ro.height = 144u;
            ro.shadowMapRes = smRes;
            ro.cascadeCount = 2u;
            ro.computeGroundTruth = false;
            const auto srcFrame = scene.render(ShadowTestScene::heroCamera(), ro);

            const size_t nPix = size_t(W) * H;
            std::vector<float> posDepth(nPix * 4u), normal(nPix * 4u);
            for (uint32_t y = 0u; y < H; ++y) {
                const uint32_t sy = (y * srcFrame.height) / H;
                for (uint32_t x = 0u; x < W; ++x) {
                    const uint32_t sx = (x * srcFrame.width) / W;
                    const size_t si = size_t(sy) * srcFrame.width + sx;
                    const size_t di = size_t(y) * W + x;
                    posDepth[di * 4u + 0u] = srcFrame.worldPos[si].x;
                    posDepth[di * 4u + 1u] = srcFrame.worldPos[si].y;
                    posDepth[di * 4u + 2u] = srcFrame.worldPos[si].z;
                    posDepth[di * 4u + 3u] = srcFrame.linearDepth[si];
                    normal[di * 4u + 0u] = srcFrame.worldNormal[si].x;
                    normal[di * 4u + 1u] = srcFrame.worldNormal[si].y;
                    normal[di * 4u + 2u] = srcFrame.worldNormal[si].z;
                    normal[di * 4u + 3u] = 0.0f;
                }
            }

            const VkImageUsageFlags sUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            auto posImg = VkImageResource::create(host.ctx(), W, H, VK_FORMAT_R32G32B32A32_SFLOAT, sUsage).value();
            auto nrmImg = VkImageResource::create(host.ctx(), W, H, VK_FORMAT_R32G32B32A32_SFLOAT, sUsage).value();
            auto outImg = VkImageResource::create(host.ctx(), W, H, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT).value();
            (void)uploadImageData(host, posImg, posDepth.data(), posDepth.size() * sizeof(float));
            (void)uploadImageData(host, nrmImg, normal.data(), normal.size() * sizeof(float));

            const size_t smPix = size_t(smRes) * smRes;
            std::vector<float> smPacked(smPix * 2u);
            std::memcpy(smPacked.data(), srcFrame.shadowMaps[0].data(), smPix * sizeof(float));
            std::memcpy(smPacked.data() + smPix, srcFrame.shadowMaps[1].data(), smPix * sizeof(float));
            auto smImg = VkImageResource::create(host.ctx(), smRes, smRes, VK_FORMAT_R32_SFLOAT, sUsage, 1u, 2u, true).value();
            (void)uploadImageData(host, smImg, smPacked.data(), smPacked.size() * sizeof(float), 2u);
            auto pyrImg = VkImageResource::create(host.ctx(), smRes, smRes, VK_FORMAT_R32G32B32A32_SFLOAT,
                                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                                                  kPyramidLevels, 2u, true).value();

            auto printRow = [&](const std::string& label, const PerfSample& s) {
                std::cout << "  " << std::left << std::setw(32) << label;
                if (!s.supported) {
                    std::cout << "  [N/A on this GPU/topology]" << std::endl;
                } else {
                    std::cout << std::right << std::fixed << std::setprecision(3)
                              << "  eval=" << std::setw(6) << s.evalMs << " ms"
                              << "  pyr=" << std::setw(5) << s.pyramidMs << " ms"
                              << "  total=" << std::setw(6) << s.totalMs << " ms" << std::endl;
                }
            };

            printRow("Hard Shadow Map (1-tap)",
                     benchmarkConfig(host, W, H, smRes, 2u, srcFrame.light, posImg, nrmImg, smImg, pyrImg, outImg,
                                     Preset::Tiny, Backend::HardShadowMap, VkInferMode::InlineFp16,
                                     cynnl::ExecutionBackend::GpuFp16, iters));
            printRow("PCF 16-taps (Vogel)",
                     benchmarkConfig(host, W, H, smRes, 2u, srcFrame.light, posImg, nrmImg, smImg, pyrImg, outImg,
                                     Preset::Tiny, Backend::Pcf16, VkInferMode::InlineFp16,
                                     cynnl::ExecutionBackend::GpuFp16, iters));
            printRow("Analytical PCSS (16+16)",
                     benchmarkConfig(host, W, H, smRes, 2u, srcFrame.light, posImg, nrmImg, smImg, pyrImg, outImg,
                                     Preset::Tiny, Backend::AnalyticalPcss, VkInferMode::InlineFp16,
                                     cynnl::ExecutionBackend::GpuFp16, iters));

            const Preset presets[3] = {Preset::Tiny, Preset::Balanced, Preset::Ultra};
            const char* pLabels[3] = {"Tiny 2x16", "Balanced 2x32", "Ultra 3x48"};
            struct ModeEntry {
                const char* name;
                VkInferMode mode;
                cynnl::ExecutionBackend netB;
            };
            const ModeEntry modes[5] = {
                {"CoopVec",     VkInferMode::InlineCoopVec,    cynnl::ExecutionBackend::GpuCoopVec},
                {"CoopVec-BDA", VkInferMode::InlineBdaCoopVec, cynnl::ExecutionBackend::GpuCoopVec},
                {"CoopMat",     VkInferMode::BatchCoopMat,     cynnl::ExecutionBackend::GpuCoopMat},
                {"DP4a",        VkInferMode::InlineDp4a,       cynnl::ExecutionBackend::GpuDp4a},
                {"FP16",        VkInferMode::InlineFp16,       cynnl::ExecutionBackend::GpuFp16}
            };

            for (int pi = 0; pi < 3; ++pi) {
                for (const auto& me : modes) {
                    const std::string lbl = std::string(pLabels[pi]) + " [" + me.name + "]";
                    printRow(lbl,
                             benchmarkConfig(host, W, H, smRes, 2u, srcFrame.light, posImg, nrmImg, smImg, pyrImg, outImg,
                                             presets[pi], Backend::Neural, me.mode, me.netB, iters));
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Visual Image Dump (--dump-images <dir>)
    // -----------------------------------------------------------------------
    if (!dumpDir.empty()) {
        std::cout << "\n--- Generating Visual Comparison Dumps in '" << dumpDir << "' ---\n";
        CynsmModel model{};
        if (!modelPath.empty()) {
            auto loadRes = loadCynsmFromFile(modelPath);
            if (!loadRes.ok()) {
                std::cerr << "Failed to load model " << modelPath << ": " << loadRes.status().message << "\n";
                return 1;
            }
            model = std::move(loadRes.value());
        } else {
            train::DatasetConfig dcfg{};
            dcfg.viewCount = 12u;
            dcfg.width = 128u;
            dcfg.height = 96u;
            dcfg.rayTracedSpp = 128u;
            std::cout << "Generating 12-view 128 SPP training dataset...\n";
            auto ds = train::buildTrainingDataset(dcfg);

            train::TrainConfig tcfg{};
            tcfg.nsm.preset = Preset::Balanced;
            tcfg.nsm.learningRate = 3.5e-3f;
            tcfg.backend = train::TrainBackend::Gpu;
            tcfg.steps = trainSteps;
            tcfg.evalEvery = 250u;
            tcfg.verbose = true;

            auto trRes = train::trainModelGpuOnContext(host.ctx(), host.queue(), host.commandPool(), tcfg, ds, nullptr);
            if (!trRes.ok()) {
                std::cerr << "GPU training failed: " << trRes.status().message << "\n";
                return 1;
            }
            model = std::move(trRes.value().model);
            (void)saveCynsmToFile(model, std::filesystem::path(dumpDir) / "cynsm_balanced.cynsm");
        }

        const uint32_t dH = std::max(64u, (dumpWidth * 3u) / 4u);
        SceneRenderOptions ro{};
        ro.width = dumpWidth;
        ro.height = dH;
        ro.shadowMapRes = smRes;
        ro.cascadeCount = 2u;
        ro.lightAngularRadius = 0.042f;
        ro.rayTracedSpp = 128u;
        ro.computeGroundTruth = true;
        std::cout << "Rendering hero validation frame (" << dumpWidth << "x" << dH
                  << ", SM " << smRes << "^2, 128 SPP RT GT)...\n";
        const auto frame = scene.render(ShadowTestScene::heroCamera(), ro);

        // Upload frame & run all 4 methods on GPU
        const size_t nPix = size_t(frame.width) * frame.height;
        std::vector<float> posDepth(nPix * 4u), normal(nPix * 4u);
        for (size_t i = 0; i < nPix; ++i) {
            posDepth[i * 4u + 0u] = frame.worldPos[i].x;
            posDepth[i * 4u + 1u] = frame.worldPos[i].y;
            posDepth[i * 4u + 2u] = frame.worldPos[i].z;
            posDepth[i * 4u + 3u] = frame.linearDepth[i];
            normal[i * 4u + 0u] = frame.worldNormal[i].x;
            normal[i * 4u + 1u] = frame.worldNormal[i].y;
            normal[i * 4u + 2u] = frame.worldNormal[i].z;
            normal[i * 4u + 3u] = 0.0f;
        }
        const VkImageUsageFlags sUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        auto posImg = VkImageResource::create(host.ctx(), frame.width, frame.height, VK_FORMAT_R32G32B32A32_SFLOAT, sUsage).value();
        auto nrmImg = VkImageResource::create(host.ctx(), frame.width, frame.height, VK_FORMAT_R32G32B32A32_SFLOAT, sUsage).value();
        auto outImg = VkImageResource::create(host.ctx(), frame.width, frame.height, VK_FORMAT_R32_SFLOAT,
                                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT).value();
        (void)uploadImageData(host, posImg, posDepth.data(), posDepth.size() * sizeof(float));
        (void)uploadImageData(host, nrmImg, normal.data(), normal.size() * sizeof(float));

        const size_t smPix = size_t(smRes) * smRes;
        std::vector<float> smPacked(smPix * 2u);
        std::memcpy(smPacked.data(), frame.shadowMaps[0].data(), smPix * sizeof(float));
        std::memcpy(smPacked.data() + smPix, frame.shadowMaps[1].data(), smPix * sizeof(float));
        auto smImg = VkImageResource::create(host.ctx(), smRes, smRes, VK_FORMAT_R32_SFLOAT, sUsage, 1u, 2u, true).value();
        (void)uploadImageData(host, smImg, smPacked.data(), smPacked.size() * sizeof(float), 2u);
        auto pyrImg = VkImageResource::create(host.ctx(), smRes, smRes, VK_FORMAT_R32G32B32A32_SFLOAT,
                                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                                              kPyramidLevels, 2u, true).value();

        VkNsmSessionCreateInfo sci{};
        sci.config = model.config;
        sci.maxWidth = frame.width;
        sci.maxHeight = frame.height;
        auto sess = VkNsmSession::create(host.ctx(), sci).value();
        (void)sess.updateLightDesc(frame.light);
        (void)sess.uploadFromCpu(host.queue(), host.commandPool(), model.network, model.normalization);
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)sess.recordBuildPyramid(cmd, smImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, pyrImg, 2u);
        });

        auto runMethod = [&](Backend b) -> std::vector<float> {
            VkEvaluateInputs ein{frame.width, frame.height, smRes, smRes,
                posImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                nrmImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                pyrImg.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                outImg.fullView(), VK_IMAGE_LAYOUT_GENERAL, &b};
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                outImg.recordTransition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                (void)sess.recordEvaluate(cmd, ein);
            });
            return downloadImageR32F(host, outImg).value();
        };

        const auto vHard = runMethod(Backend::HardShadowMap);
        const auto vPcf = runMethod(Backend::Pcf16);
        const auto vPcss = runMethod(Backend::AnalyticalPcss);
        const auto vNeural = runMethod(Backend::Neural);

        const std::filesystem::path dir(dumpDir);
        (void)writePpmGrayscale(dir / "gt_rt_soft.ppm", frame.gtVisibility, frame.width, frame.height, frame.linearDepth);
        (void)writePpmGrayscale(dir / "hard_sm.ppm", vHard, frame.width, frame.height, frame.linearDepth);
        (void)writePpmGrayscale(dir / "pcf16.ppm", vPcf, frame.width, frame.height, frame.linearDepth);
        (void)writePpmGrayscale(dir / "pcss.ppm", vPcss, frame.width, frame.height, frame.linearDepth);
        (void)writePpmGrayscale(dir / "cynsm_neural.ppm", vNeural, frame.width, frame.height, frame.linearDepth);
        (void)writePpmErrorHeatmap(dir / "error_heatmap.ppm", vNeural, frame.gtVisibility,
                                   frame.width, frame.height, 5.0f, frame.linearDepth);

        auto printQuality = [&](const char* name, const std::vector<float>& v) {
            const auto q = computeQualityMetrics(v, frame.gtVisibility, frame);
            std::cout << "  " << std::left << std::setw(18) << name
                      << std::right << std::fixed
                      << "  PSNR=" << std::setprecision(2) << std::setw(5) << q.psnrDb << " dB"
                      << "  MAE=" << std::setprecision(4) << q.mae
                      << "  PenumbraMAE=" << q.penumbraMae
                      << "  ContactMAE=" << q.contactMae
                      << "  AcneMAE=" << q.grazingAcneMae << "\n";
        };
        std::cout << "\nQuality vs 128 SPP Ray-Traced Area-Light GT (SM " << smRes << "^2):\n";
        printQuality("Hard SM", vHard);
        printQuality("PCF 16-taps", vPcf);
        printQuality("Analytical PCSS", vPcss);
        printQuality("CyNSM Neural", vNeural);
        std::cout << "Dumped 6 PPM files to " << std::filesystem::absolute(dir).string() << "\n";
    }

    return 0;
}
