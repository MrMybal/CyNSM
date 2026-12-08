// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynsm/core/loss.hpp"
#include "cynnl/core/types.hpp"

#include <vector>

TEST_CASE("Shadow loss analytical gradient matches central finite differences (DirectVisibility)") {
    const uint32_t W = 8u, H = 6u;
    const size_t N = W * H;

    cynnl::Rng rng(777ull);
    std::vector<float> pred(N);
    std::vector<float> target(N);
    std::vector<uint8_t> mask(N, 1u);

    for (size_t i = 0; i < N; ++i) {
        pred[i] = rng.nextUniform(0.08f, 0.92f);
        target[i] = rng.nextUniform(0.0f, 1.0f);
        if (i % 11u == 0u) {
            mask[i] = 0u; // Include sky/invalid pixels to verify zero-masking
        }
    }

    cynsm::LossConfig cfg{};
    cfg.bceWeight = 0.35f;
    cfg.charbonnierWeight = 1.0f;
    cfg.spatialGradWeight = 0.45f;
    cfg.penumbraBoost = 2.0f;
    cfg.contactEdgeBoost = 2.5f;

    auto reportRes = cynsm::checkShadowLossGradFiniteDiff(
        pred, target, mask, W, H, cfg, cynsm::OutputMode::DirectVisibility, {}, 1e-4f, 1e-2, 1e-4);
    REQUIRE(reportRes.ok());
    const auto& rep = reportRes.value();
    MESSAGE("DirectVisibility finite-diff: maxAbsErr=", rep.maxAbsError, " maxRelErr=", rep.maxRelError);
    CHECK(rep.passed);
    CHECK(rep.maxAbsError < 5e-4);
}

TEST_CASE("Shadow loss analytical gradient matches central finite differences (HybridFilter)") {
    const uint32_t W = 6u, H = 5u;
    const size_t N = W * H;

    cynnl::Rng rng(888ull);
    std::vector<float> pred(N * 3u);
    std::vector<float> target(N);
    std::vector<float> adaptVis(N);
    std::vector<uint8_t> mask(N, 1u);

    for (size_t i = 0; i < N; ++i) {
        pred[i * 3u + 0u] = rng.nextUniform(0.12f, 0.88f);
        pred[i * 3u + 1u] = rng.nextUniform(0.12f, 0.88f);
        pred[i * 3u + 2u] = rng.nextUniform(0.12f, 0.88f);
        target[i] = rng.nextUniform(0.0f, 1.0f);
        adaptVis[i] = rng.nextUniform(0.05f, 0.95f);
        if (i % 9u == 0u) mask[i] = 0u;
    }

    cynsm::LossConfig cfg{};
    auto reportRes = cynsm::checkShadowLossGradFiniteDiff(
        pred, target, mask, W, H, cfg, cynsm::OutputMode::HybridFilter, adaptVis, 1e-4f, 1e-2, 1e-4);
    REQUIRE(reportRes.ok());
    const auto& rep = reportRes.value();
    MESSAGE("HybridFilter finite-diff: maxAbsErr=", rep.maxAbsError, " maxRelErr=", rep.maxRelError);
    CHECK(rep.passed);
    CHECK(rep.maxAbsError < 5e-4);
}
