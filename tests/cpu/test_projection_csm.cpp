// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynsm/core/features.hpp"
#include "cynsm/core/projection.hpp"
#include "cynsm/core/pyramid.hpp"

#include <array>
#include <cmath>
#include <vector>

TEST_CASE("CSM multi-cascade selection and smooth blending") {
    cynsm::LightDesc light{};
    light.type = cynsm::LightType::DirectionalCsm;
    light.cascadeCount = 4u;
    light.cascadeBlendFraction = 0.2f;

    const float splits[5] = {0.1f, 5.0f, 15.0f, 35.0f, 80.0f};
    for (uint32_t c = 0u; c < 4u; ++c) {
        light.cascades[c].splitNear = splits[c];
        light.cascades[c].splitFar = splits[c + 1u];
        light.cascades[c].width = 512u;
        light.cascades[c].height = 512u;
        light.cascades[c].texelWorldSize = 0.01f * static_cast<float>(1u << c);
        light.cascades[c].depthRange = 40.0f;
    }
    REQUIRE(cynsm::validateLightDesc(light).ok());

    // Well inside cascade 0 -> no blend
    auto s0 = cynsm::selectCascade(light, 2.0f);
    CHECK(s0.primaryIndex == 0u);
    CHECK(s0.blendFactor == doctest::Approx(0.0f));

    // Near end of cascade 0 -> smoothly blending into cascade 1
    auto sBlend = cynsm::selectCascade(light, 4.6f);
    CHECK(sBlend.primaryIndex == 0u);
    CHECK(sBlend.secondaryIndex == 1u);
    CHECK(sBlend.blendFactor > 0.1f);
    CHECK(sBlend.blendFactor < 0.99f);

    // Cascade 2
    auto s2 = cynsm::selectCascade(light, 20.0f);
    CHECK(s2.primaryIndex == 2u);
    CHECK(s2.blendFactor == doctest::Approx(0.0f));

    // Last cascade never blends past cascadeCount - 1
    auto s3 = cynsm::selectCascade(light, 79.0f);
    CHECK(s3.primaryIndex == 3u);
    CHECK(s3.secondaryIndex == 3u);
    CHECK(s3.blendFactor == doctest::Approx(0.0f));
}

TEST_CASE("Spot perspective projection and depth linearization") {
    cynsm::LightDesc spot{};
    spot.type = cynsm::LightType::SpotPerspective;
    spot.cascadeCount = 1u;
    spot.worldPosition = {0.0f, 10.0f, 0.0f};
    spot.lightWorldRadius = 0.3f;

    auto& cd = spot.cascades[0];
    cd.zNear = 1.0f;
    cd.zFar = 21.0f;
    cd.depthRange = 20.0f;
    cd.width = 512u;
    cd.height = 512u;
    cd.texelWorldSize = 0.02f;
    const auto view = cynsm::Mat4::lookAtRH(spot.worldPosition, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f});
    const auto proj = cynsm::Mat4::perspectiveZO(1.0f, 1.0f, cd.zNear, cd.zFar);
    cd.worldToLightClip = cynsm::Mat4::multiply(proj, view);

    // Point straight beneath light at y = 0 -> distance = 10 -> linear depth = (10 - 1) / 20 = 0.45
    const auto p = cynsm::projectToCascade(spot, 0u, {0.0f, 0.0f, 0.0f});
    CHECK(p.inside);
    CHECK(p.u == doctest::Approx(0.5f).epsilon(1e-4f));
    CHECK(p.v == doctest::Approx(0.5f).epsilon(1e-4f));
    CHECK(p.receiverDepth == doctest::Approx(0.45f).epsilon(1e-4f));
    CHECK(p.lightAngularRadius == doctest::Approx(std::atan2(0.3f, 10.0f)).epsilon(1e-4f));
}

TEST_CASE("Shadow map pyramid min/mean/variance invariants and finite feature extraction") {
    const uint32_t W = 64u, H = 64u;
    std::vector<float> sm(W * H, 0.8f);
    // Insert a blocker patch at depth 0.3 in the left half
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W / 2u; ++x) {
            sm[y * W + x] = 0.3f;
        }
    }

    cynsm::CpuShadowPyramid pyr;
    REQUIRE(pyr.build(sm, W, H).ok());
    CHECK(pyr.levelCount() == cynsm::kPyramidLevels);
    CHECK(pyr.width(4u) == 4u);
    CHECK(pyr.height(4u) == 4u);

    // Check pyramid invariants across every level
    for (uint32_t lvl = 0u; lvl < pyr.levelCount(); ++lvl) {
        for (const auto& t : pyr.levelData(lvl)) {
            CHECK(t.zMin <= t.zMean + 1e-5f);
            CHECK(t.zMean <= t.zMax + 1e-5f);
            CHECK(t.zMeanSq + 1e-5f >= t.zMean * t.zMean);
        }
    }

    // Center UV sits right on the blocker boundary -> features must all be finite and bounded
    cynsm::ShadowProjection sp{};
    sp.u = 0.5f;
    sp.v = 0.5f;
    sp.receiverDepth = 0.8f;
    sp.depthRange = 20.0f;
    sp.texelWorldSize = 0.05f;
    sp.lightAngularRadius = 0.04f;
    sp.inside = true;

    std::array<float, cynsm::kFeatureDim> feat{};
    cynsm::extractShadowFeatures(sp, pyr, 0.7f, 6.0f, feat);
    for (uint32_t i = 0u; i < cynsm::kFeatureDim; ++i) {
        CHECK(std::isfinite(feat[i]));
        CHECK(feat[i] >= -1.01f);
        CHECK(feat[i] <= 1.01f);
    }
    // Blocker ratio and penumbra estimate should be strictly > 0 on the edge
    CHECK(feat[28] > 0.1f);
    CHECK(feat[29] > 0.1f);
}
