// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/vk/vk_trainer.hpp"
#include "cynsm/core/features.hpp"
#include "cynsm/vk/shader_source.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/network.hpp"

#if defined(CYNSM_HAS_VK_HEADLESS) && CYNSM_HAS_VK_HEADLESS
#include "cynnl/vk/headless_host.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

namespace cynsm::train {

namespace {

uint32_t divUp(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

struct GpuViewBuffers {
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t pixelCount = 0u;
    uint32_t validCount = 0u;
    cynnl::vk::GpuBuffer features;
    cynnl::vk::GpuBuffer targets;
    cynnl::vk::GpuBuffer validMask;
    cynnl::vk::GpuBuffer adaptiveVis;
};

Result<cynnl::vk::GpuBuffer> uploadToDeviceBuffer(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const void* srcData,
    VkDeviceSize byteSize) {
    const VkDeviceSize safeSize = std::max<VkDeviceSize>(byteSize, 16u);
    auto stageRes = cynnl::vk::GpuBuffer::create(
        ctx, safeSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stageRes.ok()) return stageRes.status();
    if (byteSize > 0u) {
        if (auto st = stageRes.value().uploadHost(srcData, byteSize); !st.ok()) return st;
    }

    auto devRes = cynnl::vk::GpuBuffer::create(
        ctx, safeSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!devRes.ok()) return devRes.status();

    if (auto st = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy copy{0u, 0u, safeSize};
            ctx.table().vkCmdCopyBuffer(cmd, stageRes.value().handle(), devRes.value().handle(), 1u, &copy);
            ctx.barrierTransferToCompute(cmd);
        }); !st.ok()) {
        return st;
    }
    return devRes;
}

} // namespace

Result<TrainResult> trainModelGpuOnContext(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const TrainConfig& trainCfg,
    std::span<const TrainingViewSample> trainViews,
    const RenderedFrame* validationFrame,
    const std::function<void(const TrainProgress&)>& onProgress) {
    if (!ctx.valid() || trainViews.empty()) {
        return Status::error(StatusCode::InvalidArgument, "trainModelGpuOnContext: invalid context or empty dataset");
    }

    NsmConfig cfg = trainCfg.nsm;
    applyPresetDefaults(cfg);
    if (auto st = validateConfig(cfg); !st.ok()) {
        return st;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Optional feature normalization
    FeatureNormalization norm{};
    std::vector<TrainingViewSample> normalizedViews;
    std::span<const TrainingViewSample> activeViews = trainViews;
    if (trainCfg.computeFeatureNorm) {
        std::array<double, kFeatureDim> sum{}, sumSq{};
        uint64_t count = 0u;
        for (const auto& v : trainViews) {
            const size_t nPix = static_cast<size_t>(v.width) * v.height;
            for (size_t i = 0; i < nPix; ++i) {
                if (!v.validMask.empty() && v.validMask[i] == 0u) continue;
                const float* f = v.features.data() + i * kFeatureDim;
                for (uint32_t d = 0u; d < kFeatureDim; ++d) {
                    sum[d] += f[d];
                    sumSq[d] += double(f[d]) * double(f[d]);
                }
                ++count;
            }
        }
        if (count > 0u) {
            norm.enabled = 1u;
            const double invN = 1.0 / double(count);
            for (uint32_t d = 0u; d < kFeatureDim; ++d) {
                const double m = sum[d] * invN;
                const double var = std::max(sumSq[d] * invN - m * m, 1e-6);
                norm.mean[d] = static_cast<float>(m);
                norm.invStd[d] = static_cast<float>(1.0 / std::sqrt(var));
            }
            normalizedViews.assign(trainViews.begin(), trainViews.end());
            for (auto& v : normalizedViews) {
                const size_t nPix = static_cast<size_t>(v.width) * v.height;
                for (size_t p = 0; p < nPix; ++p) {
                    applyFeatureNormalization(
                        std::span<float, kFeatureDim>(v.features.data() + p * kFeatureDim, kFeatureDim), norm);
                }
            }
            activeViews = normalizedViews;
        }
    }

    // Create CPU seed network + GPU VkNetwork with LossType::External (Split Forward / Backward)
    auto cpuNetRes = cynnl::CpuNetwork::create(makeNetworkConfig(cfg));
    if (!cpuNetRes.ok()) return cpuNetRes.status();
    auto cpuNet = std::move(cpuNetRes.value());

    uint32_t maxPixels = 0u;
    for (const auto& v : activeViews) {
        maxPixels = std::max(maxPixels, v.width * v.height);
    }

    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = makeNetworkConfig(cfg);
    nci.maxBatchSize = maxPixels;
    nci.maxTrainBatchSize = maxPixels;
    nci.maxInferBatchSize = maxPixels;
    nci.enableTraining = true;
    nci.inferBackend = cynnl::ExecutionBackend::Auto;
    nci.trainBackend = cynnl::ExecutionBackend::Auto;
    nci.maxFramesInFlight = 0u;

    auto vkNetRes = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!vkNetRes.ok()) return vkNetRes.status();
    auto vkNet = std::move(vkNetRes.value());
    if (auto st = vkNet.uploadFromCpu(queue, cmdPool, cpuNet); !st.ok()) return st;

    // Create GPU loss + analytical gradient compute kernel (nsm_loss_grad.slang)
    const auto lossSpv = cynsm::vk::embeddedSpirv("nsm_loss_grad");
    if (lossSpv.empty()) {
        return Status::error(StatusCode::Unsupported, "trainModelGpu: embedded nsm_loss_grad SPIR-V unavailable");
    }
    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = lossSpv;
    kd.entryPoint = "main";
    kd.storageBufferCount = 6u;
    kd.pushConstantBytes = 48u;
    auto kLossRes = cynnl::vk::ComputeKernel::create(ctx, kd);
    if (!kLossRes.ok()) return kLossRes.status();
    auto kLoss = std::move(kLossRes.value());

    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, {});
    if (!arenaRes.ok()) return arenaRes.status();
    auto arena = std::move(arenaRes.value());

    // Upload all training views to VRAM once
    std::vector<GpuViewBuffers> gpuViews;
    gpuViews.reserve(activeViews.size());
    for (const auto& v : activeViews) {
        GpuViewBuffers gv{};
        gv.width = v.width;
        gv.height = v.height;
        gv.pixelCount = v.width * v.height;

        std::vector<uint32_t> maskU32(gv.pixelCount, 1u);
        uint32_t vc = 0u;
        for (uint32_t i = 0u; i < gv.pixelCount; ++i) {
            const uint32_t m = v.validMask.empty() ? 1u : (v.validMask[i] != 0u ? 1u : 0u);
            maskU32[i] = m;
            vc += m;
        }
        gv.validCount = vc;

        auto fBuf = uploadToDeviceBuffer(ctx, queue, cmdPool, v.features.data(),
                                         v.features.size() * sizeof(float));
        if (!fBuf.ok()) return fBuf.status();
        gv.features = std::move(fBuf.value());

        auto tBuf = uploadToDeviceBuffer(ctx, queue, cmdPool, v.targetVis.data(),
                                         v.targetVis.size() * sizeof(float));
        if (!tBuf.ok()) return tBuf.status();
        gv.targets = std::move(tBuf.value());

        auto mBuf = uploadToDeviceBuffer(ctx, queue, cmdPool, maskU32.data(),
                                         maskU32.size() * sizeof(uint32_t));
        if (!mBuf.ok()) return mBuf.status();
        gv.validMask = std::move(mBuf.value());

        auto aBuf = uploadToDeviceBuffer(ctx, queue, cmdPool, v.adaptiveVis.data(),
                                         v.adaptiveVis.size() * sizeof(float));
        if (!aBuf.ok()) return aBuf.status();
        gv.adaptiveVis = std::move(aBuf.value());

        gpuViews.push_back(std::move(gv));
    }

    const uint32_t outDim = vkNet.outputDim();
    auto gradBufRes = cynnl::vk::GpuBuffer::create(
        ctx, uint64_t(maxPixels) * outDim * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!gradBufRes.ok()) return gradBufRes.status();
    auto gradBuf = std::move(gradBufRes.value());

    auto lossAccumRes = cynnl::vk::GpuBuffer::create(
        ctx, 16u,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!lossAccumRes.ok()) return lossAccumRes.status();
    auto lossAccumBuf = std::move(lossAccumRes.value());

    auto lossReadbackRes = cynnl::vk::GpuBuffer::create(
        ctx, 16u,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!lossReadbackRes.ok()) return lossReadbackRes.status();
    auto lossReadbackBuf = std::move(lossReadbackRes.value());

    struct LossPC {
        uint32_t width, height, validCount, outputMode;
        float bceWeight, charbWeight, spatialGradWeight, penumbraBoost;
        float contactEdgeBoost, bceEps, charbEps, spatialGradEps;
    };
    static_assert(sizeof(LossPC) == 48, "LossPC must be 48 bytes");

    double initialLoss = 0.0;
    double finalLoss = 0.0;

    // Chunked GPU submissions (up to 16 steps per submit, flushing on step 0 and eval boundaries)
    uint32_t step = 0u;
    while (step < trainCfg.steps) {
        const uint32_t chunkMax = (step == 0u) ? 1u : 16u;
        uint32_t chunkEnd = std::min(step + chunkMax, trainCfg.steps);
        if (trainCfg.evalEvery > 0u && step > 0u) {
            const uint32_t nextEval = ((step / trainCfg.evalEvery) + 1u) * trainCfg.evalEvery;
            chunkEnd = std::min(chunkEnd, std::min(nextEval, trainCfg.steps));
        }

        Status recErr = Status::success();
        auto subSt = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            for (uint32_t s = step; s < chunkEnd; ++s) {
                const auto& gv = gpuViews[s % gpuViews.size()];
                const auto featSlice = gv.features.slice(0u, uint64_t(gv.pixelCount) * kFeatureDim * sizeof(float));
                const auto outSlice = vkNet.trainOutputsBuffer();
                const auto gradSlice = gradBuf.slice(0u, uint64_t(gv.pixelCount) * outDim * sizeof(float));

                // 1. CyNNL 0.4.0 Split Forward
                if (auto st = vkNet.recordTrainForward(cmd, featSlice, {}, gv.pixelCount, 0u); !st.ok()) {
                    recErr = st;
                    return;
                }

                // Zero loss accumulator and wait for forward outputs
                ctx.table().vkCmdFillBuffer(cmd, lossAccumBuf.handle(), 0u, 4u, 0u);
                ctx.barrierAllComputeTransfer(cmd);

                // 2. Host Slang Loss + Exact Analytical Gradient (BCE + Charbonnier + Spatial Grad)
                LossPC lpc{
                    gv.width, gv.height, gv.validCount, static_cast<uint32_t>(cfg.outputMode),
                    cfg.loss.bceWeight, cfg.loss.charbonnierWeight, cfg.loss.spatialGradWeight,
                    cfg.loss.penumbraBoost, cfg.loss.contactEdgeBoost,
                    cfg.loss.bceEpsilon, cfg.loss.charbonnierEps, cfg.loss.spatialGradEps
                };
                const std::array<cynnl::vk::BufferSlice, 6> lBufs{{
                    outSlice,
                    gv.targets.slice(0u, uint64_t(gv.pixelCount) * sizeof(float)),
                    gv.validMask.slice(0u, uint64_t(gv.pixelCount) * sizeof(uint32_t)),
                    gv.adaptiveVis.slice(0u, uint64_t(gv.pixelCount) * sizeof(float)),
                    gradSlice,
                    lossAccumBuf.slice(0u, 4u)
                }};
                if (auto st = kLoss.bind(cmd, lBufs, &lpc, sizeof(lpc), &arena); !st.ok()) {
                    recErr = st;
                    return;
                }
                kLoss.dispatch(cmd, divUp(gv.width, 8u), divUp(gv.height, 8u), 1u);
                ctx.barrierComputeToCompute(cmd);

                // 3. CyNNL 0.4.0 Split Backward + Adam + EMA update
                if (auto st = vkNet.recordTrainBackward(cmd, featSlice, gradSlice, gv.pixelCount, 0u, 1.0f); !st.ok()) {
                    recErr = st;
                    return;
                }
            }

            // Copy last step's loss to host readback buffer
            ctx.barrierComputeToTransfer(cmd);
            VkBufferCopy copy{0u, 0u, 4u};
            ctx.table().vkCmdCopyBuffer(cmd, lossAccumBuf.handle(), lossReadbackBuf.handle(), 1u, &copy);
            ctx.barrierToHost(cmd);
        });
        if (!subSt.ok()) return subSt;
        if (!recErr.ok()) return recErr;

        float stepLossF = 0.0f;
        if (auto st = lossReadbackBuf.downloadHost(&stepLossF, sizeof(float)); !st.ok()) return st;
        if (step == 0u) {
            initialLoss = static_cast<double>(stepLossF);
        }
        finalLoss = static_cast<double>(stepLossF);
        step = chunkEnd;

        const bool isEval = (trainCfg.evalEvery > 0u) &&
                            ((step % trainCfg.evalEvery == 0u) || (step == trainCfg.steps));
        if (isEval && (onProgress || trainCfg.verbose)) {
            TrainProgress prog{};
            prog.step = step;
            prog.totalSteps = trainCfg.steps;
            prog.loss = finalLoss;
            if (validationFrame != nullptr) {
                if (auto st = vkNet.downloadToCpu(queue, cmdPool, cpuNet); st.ok()) {
                    auto tmpSessRes = CpuNsmSession::create(cfg);
                    if (tmpSessRes.ok()) {
                        tmpSessRes.value().normalization() = norm;
                        tmpSessRes.value().network().mlpMasterParams() = cpuNet.mlpMasterParams();
                        tmpSessRes.value().network().mlpEmaParams() = cpuNet.mlpEmaParams();
                        tmpSessRes.value().network().syncDerivedWeights();
                        std::vector<float> valPred(size_t(validationFrame->width) * validationFrame->height, 1.0f);
                        Backend bNeural = Backend::Neural;
                        (void)tmpSessRes.value().evaluate(validationFrame->gbufferView(), validationFrame->light,
                                                          validationFrame->pyramids, valPred, nullptr, &bNeural,
                                                          cfg.enableEma);
                        const auto qm = computeQualityMetrics(valPred, validationFrame->gtVisibility, *validationFrame);
                        prog.valPsnrDb = qm.psnrDb;
                        prog.valMae = qm.mae;
                    }
                }
            }
            if (onProgress) onProgress(prog);
            if (trainCfg.verbose) {
                std::cout << "[GPU " << ctx.capabilities().deviceName << " step " << prog.step << "/" << prog.totalSteps
                          << "] loss=" << prog.loss;
                if (validationFrame != nullptr) {
                    std::cout << " valPSNR=" << prog.valPsnrDb << " dB valMAE=" << prog.valMae;
                }
                std::cout << "\n";
            }
        }
    }

    if (auto st = vkNet.downloadToCpu(queue, cmdPool, cpuNet); !st.ok()) {
        return st;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    CynsmModel model{};
    model.config = cfg;
    model.normalization = norm;
    model.metadata.preset = static_cast<uint32_t>(cfg.preset);
    model.metadata.outputMode = static_cast<uint32_t>(cfg.outputMode);
    model.metadata.trainingSteps = trainCfg.steps;
    model.network = std::move(cpuNet);

    TrainResult res{};
    res.usedBackend = TrainBackend::Gpu;
    res.deviceName = ctx.capabilities().deviceName + " (" +
                     cynnl::executionBackendName(vkNet.activeTrainBackend()) + ")";
    res.initialLoss = initialLoss;
    res.finalLoss = finalLoss;
    res.elapsedSeconds = elapsed;

    if (validationFrame != nullptr) {
        auto sessRes = CpuNsmSession::fromModel(std::move(model));
        if (!sessRes.ok()) return sessRes.status();
        std::vector<float> valOut(size_t(validationFrame->width) * validationFrame->height, 1.0f);
        Backend bNeural = Backend::Neural;
        (void)sessRes.value().evaluate(validationFrame->gbufferView(), validationFrame->light,
                                       validationFrame->pyramids, valOut, nullptr, &bNeural, cfg.enableEma);
        res.valMetrics = computeQualityMetrics(valOut, validationFrame->gtVisibility, *validationFrame);
        sessRes.value().metadata().trainPsnrDb = static_cast<float>(res.valMetrics.psnrDb);
        sessRes.value().metadata().trainMae = static_cast<float>(res.valMetrics.mae);

        CynsmModel finalModel{};
        finalModel.config = sessRes.value().config();
        finalModel.metadata = sessRes.value().metadata();
        finalModel.normalization = sessRes.value().normalization();
        finalModel.network = std::move(sessRes.value().network());
        res.model = std::move(finalModel);
    } else {
        res.model = std::move(model);
    }

    return res;
}

Result<TrainResult> trainModelGpu(
    const TrainConfig& trainCfg,
    std::span<const TrainingViewSample> trainViews,
    const RenderedFrame* validationFrame,
    const std::function<void(const TrainProgress&)>& onProgress) {
#if defined(CYNSM_HAS_VK_HEADLESS) && CYNSM_HAS_VK_HEADLESS
    cynnl::vk::HeadlessHostOptions ho{};
    ho.deviceNameFilter = trainCfg.vkDeviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(ho);
    if (!hostRes.ok()) {
        return hostRes.status();
    }
    auto& host = *hostRes.value();
    return trainModelGpuOnContext(host.ctx(), host.queue(), host.commandPool(),
                                  trainCfg, trainViews, validationFrame, onProgress);
#else
    (void)trainCfg; (void)trainViews; (void)validationFrame; (void)onProgress;
    return Status::error(StatusCode::Unsupported, "trainModelGpu requires cynnl::vk_headless");
#endif
}

} // namespace cynsm::train
