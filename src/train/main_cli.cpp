// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/format.hpp"
#include "cynsm/core/test_scene.hpp"
#include "cynsm/train/trainer.hpp"
#include "cynsm/version.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void printUsage() {
    std::cout
        << "cynsm-train v" << cynsm::kVersionString << " - Cy Neural Shadow Map Trainer (100% C++20 + Vulkan)\n"
        << "Usage: cynsm-train [options]\n"
        << "  --backend auto|gpu|cpu     Training backend (default: auto)\n"
        << "  --preset tiny|balanced|ultra  Network preset (default: balanced)\n"
        << "  --output-mode direct|hybrid   Network output mode (default: direct)\n"
        << "  --steps <N>                Training steps (default: 600)\n"
        << "  --views <N>                Synthetic multi-view count (default: 8)\n"
        << "  --res <W>                  Training view width (height = 3*W/4, default: 128)\n"
        << "  --spp <N>                  Ray-traced area-light GT SPP (default: 128)\n"
        << "  --lr <float>               Learning rate (default: 0.003)\n"
        << "  --device <substr>          Vulkan device substring filter\n"
        << "  --out <path.cynsm>         Output .cynsm file (default: model.cynsm)\n"
        << "  --help                     Show this message\n";
}

} // namespace

int main(int argc, char** argv) {
    cynsm::train::TrainConfig tcfg{};
    cynsm::train::DatasetConfig dcfg{};
    std::string outPath = "model.cynsm";
    tcfg.steps = 600u;
    tcfg.evalEvery = 100u;
    tcfg.verbose = true;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto nextVal = [&](const char* flag) -> std::string_view {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string_view(argv[++i]);
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--backend") {
            const auto v = nextVal("--backend");
            if (v == "auto") tcfg.backend = cynsm::train::TrainBackend::Auto;
            else if (v == "cpu") tcfg.backend = cynsm::train::TrainBackend::Cpu;
            else if (v == "gpu") tcfg.backend = cynsm::train::TrainBackend::Gpu;
            else { std::cerr << "Unknown backend: " << v << "\n"; return 2; }
        } else if (arg == "--preset") {
            const auto v = nextVal("--preset");
            if (v == "tiny") tcfg.nsm.preset = cynsm::Preset::Tiny;
            else if (v == "balanced") tcfg.nsm.preset = cynsm::Preset::Balanced;
            else if (v == "ultra") tcfg.nsm.preset = cynsm::Preset::Ultra;
            else { std::cerr << "Unknown preset: " << v << "\n"; return 2; }
        } else if (arg == "--output-mode") {
            const auto v = nextVal("--output-mode");
            if (v == "direct") tcfg.nsm.outputMode = cynsm::OutputMode::DirectVisibility;
            else if (v == "hybrid") tcfg.nsm.outputMode = cynsm::OutputMode::HybridFilter;
            else { std::cerr << "Unknown output-mode: " << v << "\n"; return 2; }
        } else if (arg == "--steps") {
            tcfg.steps = static_cast<uint32_t>(std::stoul(std::string(nextVal("--steps"))));
        } else if (arg == "--views") {
            dcfg.viewCount = static_cast<uint32_t>(std::stoul(std::string(nextVal("--views"))));
        } else if (arg == "--res") {
            dcfg.width = static_cast<uint32_t>(std::stoul(std::string(nextVal("--res"))));
            dcfg.height = std::max(16u, (dcfg.width * 3u) / 4u);
        } else if (arg == "--spp") {
            dcfg.rayTracedSpp = static_cast<uint32_t>(std::stoul(std::string(nextVal("--spp"))));
        } else if (arg == "--lr") {
            tcfg.nsm.learningRate = std::stof(std::string(nextVal("--lr")));
        } else if (arg == "--device") {
            tcfg.vkDeviceFilter = std::string(nextVal("--device"));
        } else if (arg == "--out") {
            outPath = std::string(nextVal("--out"));
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            printUsage();
            return 2;
        }
    }

    cynsm::applyPresetDefaults(tcfg.nsm);
    std::cout << "CyNSM Trainer v" << cynsm::kVersionString
              << " | preset=" << cynsm::presetName(tcfg.nsm.preset)
              << " (" << tcfg.nsm.hiddenLayers << "x" << tcfg.nsm.hiddenWidth << ")"
              << " | views=" << dcfg.viewCount << " (" << dcfg.width << "x" << dcfg.height
              << ", " << dcfg.rayTracedSpp << " SPP)\n";

    std::cout << "Generating multi-view ray-traced ground-truth dataset...\n";
    auto dataset = cynsm::train::buildTrainingDataset(dcfg);

    cynsm::ShadowTestScene scene;
    cynsm::SceneRenderOptions valOpts{};
    valOpts.width = 256u;
    valOpts.height = 192u;
    valOpts.shadowMapRes = 512u;
    valOpts.cascadeCount = 2u;
    valOpts.rayTracedSpp = dcfg.rayTracedSpp;
    auto valFrame = scene.render(cynsm::ShadowTestScene::heroCamera(), valOpts);

    auto trainRes = cynsm::train::trainModel(tcfg, dataset, &valFrame);
    if (!trainRes.ok()) {
        std::cerr << "Training failed: " << trainRes.status().message << "\n";
        return 1;
    }

    const auto& r = trainRes.value();
    std::cout << std::fixed << std::setprecision(4)
              << "Training completed on " << r.deviceName << " in " << r.elapsedSeconds << " s\n"
              << "  Loss: " << r.initialLoss << " -> " << r.finalLoss << "\n"
              << "  Held-out Hero View (512^2 SM): PSNR=" << std::setprecision(2) << r.valMetrics.psnrDb
              << " dB | MAE=" << std::setprecision(4) << r.valMetrics.mae
              << " | Penumbra MAE=" << r.valMetrics.penumbraMae
              << " | Contact MAE=" << r.valMetrics.contactMae
              << " | Grazing Acne MAE=" << r.valMetrics.grazingAcneMae << "\n";

    if (auto st = cynsm::saveCynsmToFile(r.model, outPath); !st.ok()) {
        std::cerr << "Failed to save " << outPath << ": " << st.message << "\n";
        return 1;
    }
    std::cout << "Saved model to " << outPath << "\n";
    return 0;
}
