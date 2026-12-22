// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/train/trainer.hpp"
#include "cynsm/core/features.hpp"
#include "cynsm/core/loss.hpp"
#include "cynsm/core/projection.hpp"
#include "cynnl/core/network.hpp"

#if CYNSM_HAS_VULKAN && CYNSM_HAS_VK_HEADLESS
#include "cynsm/vk/vk_trainer.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

namespace cynsm::train {

namespace {

inline constexpr float kPi = 3.14159265358979323846f;

FeatureNormalization computeFeatureNormalization(std::span<const TrainingViewSample> views) {
    FeatureNormalization norm{};
    std::array<double, kFeatureDim> sum{};
    std::array<double, kFeatureDim> sumSq{};
    uint64_t count = 0u;

    for (const auto& v : views) {
        const size_t nPix = static_cast<size_t>(v.width) * v.height;
        for (size_t i = 0; i < nPix; ++i) {
            if (!v.validMask.empty() && v.validMask[i] == 0u) {
                continue;
            }
            const float* f = v.features.data() + i * kFeatureDim;
            for (uint32_t d = 0u; d < kFeatureDim; ++d) {
                const double x = static_cast<double>(f[d]);
                sum[d] += x;
                sumSq[d] += x * x;
            }
            ++count;
        }
    }

    if (count == 0u) {
        return norm;
    }

    norm.enabled = 1u;
    const double invN = 1.0 / static_cast<double>(count);
    for (uint32_t d = 0u; d < kFeatureDim; ++d) {
        const double mean = sum[d] * invN;
        const double var = std::max(sumSq[d] * invN - mean * mean, 1e-6);
        norm.mean[d] = static_cast<float>(mean);
        norm.invStd[d] = static_cast<float>(1.0 / std::sqrt(var));
    }
    return norm;
}

} // namespace

std::vector<TrainingViewSample> buildTrainingDataset(const DatasetConfig& cfg) {
    ShadowTestScene scene;
    std::vector<TrainingViewSample> dataset;
    dataset.reserve(cfg.viewCount);

    // Dummy identity session just to run extractFrameFeatures consistently
    NsmConfig dummyCfg{};
    auto dummySess = CpuNsmSession::create(dummyCfg);

    const uint32_t smResCycle[3] = {256u, 512u, 1024u};
    const float radiusCycle[4] = {0.018f, 0.032f, 0.048f, 0.070f};
    const Vec3 lightDirs[4] = {
        {0.52f, 0.72f, 0.46f},
        {-0.45f, 0.78f, 0.42f},
        {0.35f, 0.62f, -0.70f},
        {-0.60f, 0.65f, -0.46f}
    };

    for (uint32_t i = 0u; i < cfg.viewCount; ++i) {
        const float angle = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(std::max(cfg.viewCount, 1u)) + 0.35f;
        const float camRadius = 6.2f + 1.4f * std::sin(static_cast<float>(i) * 1.7f);
        const float camHeight = 2.6f + 1.2f * std::cos(static_cast<float>(i) * 1.3f);
        const CameraDesc cam = ShadowTestScene::orbitCamera(angle, camRadius, camHeight);

        SceneRenderOptions opts{};
        opts.width = cfg.width;
        opts.height = cfg.height;
        opts.shadowMapRes = cfg.varyShadowMapRes ? smResCycle[i % 3u] : 512u;
        opts.lightAngularRadius = cfg.varyLightRadius ? radiusCycle[i % 4u] : 0.042f;
        opts.directionToLight = lightDirs[i % 4u];
        opts.rayTracedSpp = cfg.rayTracedSpp;
        opts.computeGroundTruth = true;
        opts.seed = cfg.seed + static_cast<uint64_t>(i) * 1009ull;

        if (cfg.includeSpotViews && (i % 4u == 3u)) {
            opts.lightType = LightType::SpotPerspective;
            opts.cascadeCount = 1u;
            opts.spotPosition = {4.8f * std::cos(angle + 0.5f), 6.8f, 4.8f * std::sin(angle + 0.5f)};
            opts.lightWorldRadius = 0.25f + 0.10f * static_cast<float>(i % 3u);
        } else {
            opts.lightType = LightType::DirectionalCsm;
            opts.cascadeCount = (i % 2u == 0u) ? 2u : 3u;
        }

        const RenderedFrame frame = scene.render(cam, opts);
        const size_t nPix = static_cast<size_t>(frame.width) * frame.height;

        TrainingViewSample sample{};
        sample.width = frame.width;
        sample.height = frame.height;
        sample.features.resize(nPix * kFeatureDim);
        sample.targetVis = frame.gtVisibility;
        sample.adaptiveVis.resize(nPix);
        sample.validMask.resize(nPix);

        (void)dummySess.value().extractFrameFeatures(
            frame.gbufferView(), frame.light, frame.pyramids,
            sample.features, sample.validMask, sample.adaptiveVis);

        // Zero out validMask for back-facing pixels (N.L <= 0 is trivially 0)
        for (size_t p = 0; p < nPix; ++p) {
            if (sample.validMask[p] != 0u) {
                const Vec3 toL = computeDirectionToLight(frame.light, frame.worldPos[p]);
                if (dot(normalize(frame.worldNormal[p]), toL) <= 0.0f) {
                    sample.validMask[p] = 0u;
                }
            }
        }

        dataset.push_back(std::move(sample));
    }

    return dataset;
}

Result<TrainResult> trainModel(
    const TrainConfig& trainCfg,
    std::span<const TrainingViewSample> trainViews,
    const RenderedFrame* validationFrame,
    const std::function<void(const TrainProgress&)>& onProgress) {
    if (trainViews.empty()) {
        return Status::error(StatusCode::InvalidArgument, "trainModel: trainViews is empty");
    }

    NsmConfig cfg = trainCfg.nsm;
    applyPresetDefaults(cfg);
    if (auto st = validateConfig(cfg); !st.ok()) {
        return st;
    }

    // Dispatch to GPU trainer when requested (or Auto with Vulkan available)
#if CYNSM_HAS_VULKAN && CYNSM_HAS_VK_HEADLESS
    if (trainCfg.backend == TrainBackend::Gpu || trainCfg.backend == TrainBackend::Auto) {
        auto gpuRes = trainModelGpu(trainCfg, trainViews, validationFrame, onProgress);
        if (gpuRes.ok() || trainCfg.backend == TrainBackend::Gpu) {
            return gpuRes;
        }
        // Auto fallback to CPU if GPU headless init fails (e.g., no Vulkan driver on CI machine)
    }
#else
    if (trainCfg.backend == TrainBackend::Gpu) {
        return Status::error(StatusCode::Unsupported,
                             "trainModel: GPU training requested but built with CYNSM_ENABLE_VULKAN=OFF");
    }
#endif

    const auto t0 = std::chrono::steady_clock::now();

    FeatureNormalization norm{};
    std::vector<TrainingViewSample> normalizedViews;
    std::span<const TrainingViewSample> activeViews = trainViews;
    if (trainCfg.computeFeatureNorm) {
        norm = computeFeatureNormalization(trainViews);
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

    auto netRes = cynnl::CpuNetwork::create(makeNetworkConfig(cfg));
    if (!netRes.ok()) {
        return netRes.status();
    }
    auto net = std::move(netRes.value());
    const uint32_t outDim = net.outputDim();

    // Workspace buffers for Split Forward / Backward via CyNNL 0.4.0 trainStepFromOutputGrad
    size_t maxPix = 0u;
    for (const auto& v : activeViews) {
        maxPix = std::max(maxPix, static_cast<size_t>(v.width) * v.height);
    }
    std::vector<float> predBuf(maxPix * outDim, 0.0f);
    std::vector<float> gradBuf(maxPix * outDim, 0.0f);

    double initialLoss = 0.0;
    double lastLoss = 0.0;

    for (uint32_t step = 0u; step < trainCfg.steps; ++step) {
        const auto& view = activeViews[step % activeViews.size()];
        const uint32_t nPix = view.width * view.height;
        const size_t nOut = static_cast<size_t>(nPix) * outDim;

        // 1. Forward inference with Master weights (matches training forward)
        if (auto st = net.tryInfer(view.features, std::span<float>(predBuf.data(), nOut),
                                   nPix, /*useEmaWeights=*/false, cynnl::CpuPrecisionMode::Fp32, 0u);
            !st.ok()) {
            return st;
        }

        // 2. Host Loss + Exact Analytical Output Gradient (BCE + Charbonnier + Spatial Grad)
        auto lossRes = computeShadowLossAndGrad(
            std::span<const float>(predBuf.data(), nOut),
            view.targetVis,
            view.validMask,
            view.width,
            view.height,
            cfg.loss,
            cfg.outputMode,
            view.adaptiveVis,
            std::span<float>(gradBuf.data(), nOut));
        if (!lossRes.ok()) {
            return lossRes.status();
        }

        const double stepLoss = lossRes.value().totalLoss;
        if (step == 0u) {
            initialLoss = stepLoss;
        }
        lastLoss = stepLoss;

        // 3. CyNNL 0.4.0 Native Split Backward + Adam + EMA update (zero pseudo-target hack!)
        auto backRes = net.trainStepFromOutputGrad(
            view.features,
            std::span<const float>(gradBuf.data(), nOut),
            nPix,
            /*networkId=*/0u,
            /*gradScale=*/1.0f,
            static_cast<float>(stepLoss));
        if (!backRes.ok()) {
            return backRes.status();
        }

        const bool shouldReport = (trainCfg.evalEvery > 0u) &&
                                  (((step + 1u) % trainCfg.evalEvery == 0u) || (step + 1u == trainCfg.steps));
        if (shouldReport && (onProgress || trainCfg.verbose)) {
            TrainProgress prog{};
            prog.step = step + 1u;
            prog.totalSteps = trainCfg.steps;
            prog.loss = stepLoss;
            if (validationFrame != nullptr) {
                std::vector<float> valPred(static_cast<size_t>(validationFrame->width) * validationFrame->height, 1.0f);
                // Temporarily evaluate using current network
                std::vector<float> valFeats(valPred.size() * kFeatureDim);
                std::vector<uint8_t> valMask(valPred.size());
                std::vector<float> valAdapt(valPred.size());
                auto tmpSessRes = CpuNsmSession::create(cfg);
                if (tmpSessRes.ok()) {
                    tmpSessRes.value().normalization() = norm;
                    (void)tmpSessRes.value().extractFrameFeatures(
                        validationFrame->gbufferView(), validationFrame->light, validationFrame->pyramids,
                        valFeats, valMask, valAdapt);
                    std::vector<float> rawOut(valPred.size() * outDim);
                    (void)net.tryInfer(valFeats, rawOut, static_cast<uint32_t>(valPred.size()),
                                       cfg.enableEma, cynnl::CpuPrecisionMode::Fp32, 0u);
                    for (size_t i = 0; i < valPred.size(); ++i) {
                        if (!(validationFrame->linearDepth[i] > 0.0f)) {
                            valPred[i] = 1.0f;
                            continue;
                        }
                        const Vec3 toL = computeDirectionToLight(validationFrame->light, validationFrame->worldPos[i]);
                        if (dot(normalize(validationFrame->worldNormal[i]), toL) <= 0.0f ||
                            !insideSpotCone(validationFrame->light, validationFrame->worldPos[i])) {
                            valPred[i] = 0.0f;
                            continue;
                        }
                        if (valMask[i] == 0u) {
                            valPred[i] = 1.0f;
                            continue;
                        }
                        valPred[i] = (cfg.outputMode == OutputMode::DirectVisibility)
                            ? std::clamp(rawOut[i], 0.0f, 1.0f)
                            : std::clamp((rawOut[i * 3u + 0u] * (1.0f - 0.5f * rawOut[i * 3u + 1u]) +
                                          valAdapt[i] * (0.5f * rawOut[i * 3u + 1u])) *
                                         (0.5f + 0.5f * rawOut[i * 3u + 2u]), 0.0f, 1.0f);
                    }
                    const auto qm = computeQualityMetrics(valPred, validationFrame->gtVisibility, *validationFrame);
                    prog.valPsnrDb = qm.psnrDb;
                    prog.valMae = qm.mae;
                }
            }
            if (onProgress) {
                onProgress(prog);
            }
            if (trainCfg.verbose) {
                std::cout << "[CPU step " << prog.step << "/" << prog.totalSteps
                          << "] loss=" << prog.loss;
                if (validationFrame != nullptr) {
                    std::cout << " valPSNR=" << prog.valPsnrDb << " dB valMAE=" << prog.valMae;
                }
                std::cout << "\n";
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    CynsmModel model{};
    model.config = cfg;
    model.normalization = norm;
    model.metadata.preset = static_cast<uint32_t>(cfg.preset);
    model.metadata.outputMode = static_cast<uint32_t>(cfg.outputMode);
    model.metadata.trainingSteps = trainCfg.steps;
    model.network = std::move(net);

    TrainResult res{};
    res.usedBackend = TrainBackend::Cpu;
    res.deviceName = "CPU (CyNNL C++20)";
    res.initialLoss = initialLoss;
    res.finalLoss = lastLoss;
    res.elapsedSeconds = elapsed;

    if (validationFrame != nullptr) {
        auto sessRes = CpuNsmSession::fromModel(std::move(model));
        if (!sessRes.ok()) {
            return sessRes.status();
        }
        std::vector<float> valOut(static_cast<size_t>(validationFrame->width) * validationFrame->height, 1.0f);
        Backend neuralB = Backend::Neural;
        (void)sessRes.value().evaluate(validationFrame->gbufferView(), validationFrame->light,
                                       validationFrame->pyramids, valOut, nullptr, &neuralB, cfg.enableEma);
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

} // namespace cynsm::train
