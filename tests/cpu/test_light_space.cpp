// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Units, atlases, cascades and cones of the light, on the CPU reference path.

#include <doctest/doctest.h>

#include "cynsm/core/analytical.hpp"
#include "cynsm/core/cpu_session.hpp"
#include "cynsm/core/features.hpp"
#include "cynsm/core/projection.hpp"
#include "../frame_variants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

using cynsm::Backend;

constexpr Backend kBackends[] = {Backend::Neural, Backend::AnalyticalPcss, Backend::Pcf16, Backend::HardShadowMap};

cynsm::CpuNsmSession makeSession() {
    cynsm::NsmConfig cfg{};
    cfg.preset = cynsm::Preset::Tiny;
    cfg.seed = 77ull;
    auto res = cynsm::CpuNsmSession::create(cfg);
    REQUIRE(res.ok());
    return std::move(res.value());
}

std::vector<float> evaluate(const cynsm::CpuNsmSession& sess, const cynsm::RenderedFrame& f, Backend backend) {
    std::vector<float> out(static_cast<size_t>(f.width) * f.height, -1.0f);
    REQUIRE(sess.evaluate(f.gbufferView(), f.light, f.pyramids, out, nullptr, &backend).ok());
    return out;
}

std::vector<float> features(const cynsm::CpuNsmSession& sess, const cynsm::RenderedFrame& f) {
    const size_t n = static_cast<size_t>(f.width) * f.height;
    std::vector<float> feat(n * cynsm::kFeatureDim);
    std::vector<uint8_t> valid(n);
    std::vector<float> adaptive(n);
    REQUIRE(sess.extractFrameFeatures(f.gbufferView(), f.light, f.pyramids, feat, valid, adaptive).ok());
    return feat;
}

double meanAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) sum += std::abs(double(a[i]) - double(b[i]));
    return sum / static_cast<double>(a.size());
}

} // namespace

TEST_CASE("A1: a host in other units gets the shadows of a host in meters") {
    const auto sess = makeSession();
    for (auto type : {cynsm::LightType::DirectionalCsm, cynsm::LightType::SpotPerspective}) {
        const auto meters = cynsm::test::renderSmallFrame(256u, type);
        // 128 units per meter scale without rounding: the result is the same to the bit.
        for (float unitsPerMeter : {128.0f, 100.0f, 0.01f}) {
            CAPTURE(static_cast<uint32_t>(type));
            CAPTURE(unitsPerMeter);
            const auto scaled = cynsm::test::inUnits(meters, unitsPerMeter);
            const double tolerance = (unitsPerMeter == 128.0f) ? 0.0 : 5e-4;
            CHECK(meanAbsDiff(features(sess, scaled), features(sess, meters)) <= tolerance);
            for (Backend b : kBackends) {
                CAPTURE(std::string(cynsm::backendName(b)));
                CHECK(meanAbsDiff(evaluate(sess, scaled, b), evaluate(sess, meters, b)) <= tolerance);
            }
        }
    }
}

TEST_CASE("A1: LightDesc::unitsPerMeter must be finite and positive") {
    cynsm::LightDesc light{};
    CHECK(light.unitsPerMeter == 1.0f);
    CHECK(cynsm::validateLightDesc(light).ok());
    for (float bad : {0.0f, -1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        light.unitsPerMeter = bad;
        CHECK_FALSE(cynsm::validateLightDesc(light).ok());
    }
}

TEST_CASE("A1: the temporal pass keeps the same history in every unit") {
    for (float unitsPerMeter : {1.0f, 100.0f, 0.01f}) {
        CAPTURE(unitsPerMeter);
        const cynsm::test::CloseUp c(unitsPerMeter);
        const cynsm::GBufferView gbuf{c.kSize, c.kSize, c.normal, c.normal, c.depth, c.motion};
        const cynsm::TemporalHistoryView history{c.prevShadow, c.prevDepth, c.normal, true};
        std::vector<float> out(c.shadow.size());
        cynsm::CpuNsmSession::applyTemporalStabilization(gbuf, c.shadow, history, c.config, out, unitsPerMeter);
        CHECK(*std::min_element(out.begin(), out.end()) == doctest::Approx(c.expected()));
        CHECK(*std::max_element(out.begin(), out.end()) == doctest::Approx(c.expected()));
    }
}

TEST_CASE("B4: a cascade never reads the tiles around its own in an atlas") {
    // A lit tile among tiles full of the nearest depth: whatever the pixel, it gets the shadows of the
    // same map alone in its texture.
    constexpr uint32_t kTile = 32u, kTiles = 3u, kAtlas = kTile * kTiles;
    std::vector<float> alone(kTile * kTile, 0.9f), atlas(kAtlas * kAtlas, 0.0f);
    for (uint32_t y = 0u; y < kTile; ++y) {
        for (uint32_t x = 0u; x < kTile; ++x) atlas[(kTile + y) * kAtlas + kTile + x] = alone[y * kTile + x];
    }
    cynsm::CpuShadowPyramid pyrAlone, pyrAtlas;
    REQUIRE(pyrAlone.build(alone, kTile, kTile).ok());
    REQUIRE(pyrAtlas.build(atlas, kAtlas, kAtlas).ok());

    cynsm::LightDesc light{};
    light.lightAngularRadius = 0.2f; // wide filters
    auto& cd = light.cascades[0];    // identity: x and y in [-1, 1], z is the depth
    cd.texelWorldSize = 0.05f;
    cd.depthRange = 40.0f;
    cynsm::LightDesc lightAtlas = light;
    lightAtlas.cascades[0].uvMinX = lightAtlas.cascades[0].uvMinY = 1.0f / 3.0f;
    lightAtlas.cascades[0].uvScaleX = lightAtlas.cascades[0].uvScaleY = 1.0f / 3.0f;
    cynsm::LightDesc lightFlipped = lightAtlas; // a host whose V axis goes the other way
    lightFlipped.cascades[0].uvMinY = 2.0f / 3.0f;
    lightFlipped.cascades[0].uvScaleY = -1.0f / 3.0f;

    uint32_t wrong[4] = {};
    for (const auto& tiled : {lightAtlas, lightFlipped}) {
        for (uint32_t iy = 0u; iy <= 64u; ++iy) {
            for (uint32_t ix = 0u; ix <= 64u; ++ix) {
                for (float depth : {0.85f, 0.95f}) { // lit, then in the shadow of the whole tile
                    const cynsm::Vec3 pos{float(ix) / 32.0f - 1.0f, float(iy) / 32.0f - 1.0f, depth};
                    const auto a = cynsm::projectToCascade(light, 0u, pos);
                    const auto b = cynsm::projectToCascade(tiled, 0u, pos);
                    REQUIRE(a.inside);
                    REQUIRE(b.inside);
                    std::array<float, cynsm::kFeatureDim> fa{}, fb{};
                    cynsm::extractShadowFeatures(a, pyrAlone, 0.9f, 5.0f, fa);
                    cynsm::extractShadowFeatures(b, pyrAtlas, 0.9f, 5.0f, fb);
                    for (uint32_t k = 0u; k < cynsm::kFeatureDim; ++k) {
                        if (k == 9u || k == 10u) continue; // offset in the texel: mirrored or rounded at .5
                        if (std::abs(fa[k] - fb[k]) > 1e-3f) { ++wrong[0]; break; }
                    }
                    wrong[1] += cynsm::evaluateHardShadowMap(a, pyrAlone, 0.9f) != cynsm::evaluateHardShadowMap(b, pyrAtlas, 0.9f);
                    wrong[2] += cynsm::evaluatePcf16(a, pyrAlone, 0.9f, ix, iy, 8.0f) !=
                                cynsm::evaluatePcf16(b, pyrAtlas, 0.9f, ix, iy, 8.0f);
                    wrong[3] += cynsm::evaluateAnalyticalPcss(a, pyrAlone, 0.9f, ix, iy) !=
                                cynsm::evaluateAnalyticalPcss(b, pyrAtlas, 0.9f, ix, iy);
                }
            }
        }
    }
    CHECK(wrong[0] == 0u); // features of the network
    CHECK(wrong[1] == 0u); // hard shadow map
    CHECK(wrong[2] == 0u); // PCF
    CHECK(wrong[3] == 0u); // PCSS
}

TEST_CASE("B4: the shadows of a scene are the same in an atlas") {
    const auto sess = makeSession();
    const cynsm::RenderedFrame frames[] = {
        cynsm::test::renderWholeMap(), cynsm::test::renderSmallFrame(128u, cynsm::LightType::DirectionalCsm, 4u),
        cynsm::test::renderSmallFrame(128u, cynsm::LightType::SpotPerspective)};
    for (const auto& frame : frames) {
        const auto atlas = cynsm::test::inAtlas(frame);
        for (Backend b : kBackends) {
            CAPTURE(&frame - frames);
            CAPTURE(std::string(cynsm::backendName(b)));
            CHECK(meanAbsDiff(evaluate(sess, atlas, b), evaluate(sess, frame, b)) < 1e-4);
        }
    }
}

TEST_CASE("B5: a blocker is seen at every pyramid level, whatever the size of the map") {
    const std::pair<uint32_t, uint32_t> sizes[] = {{33u, 33u}, {47u, 31u}, {64u, 41u}, {17u, 48u}, {5u, 3u}, {1u, 9u}};
    for (const auto& [w, h] : sizes) {
        CAPTURE(w);
        CAPTURE(h);
        uint32_t missed = 0u, wrongMean = 0u;
        cynsm::CpuShadowPyramid pyr;
        for (uint32_t blocker = 0u; blocker < w * h; ++blocker) {
            std::vector<float> sm(static_cast<size_t>(w) * h, 1.0f);
            sm[blocker] = 0.0f;
            REQUIRE(pyr.build(sm, w, h).ok());
            const float u = (static_cast<float>(blocker % w) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(blocker / w) + 0.5f) / static_cast<float>(h);
            for (uint32_t lvl = 1u; lvl < pyr.levelCount(); ++lvl) {
                // The texel over the blocker must have seen it, and no level loses or invents any of it.
                const auto x = static_cast<int32_t>(u * static_cast<float>(pyr.width(lvl)));
                const auto y = static_cast<int32_t>(v * static_cast<float>(pyr.height(lvl)));
                const auto t = pyr.fetchClamped(lvl, x, y);
                missed += !(t.zMin == 0.0f && t.zMean < 1.0f);
                double mean = 0.0;
                for (const auto& texel : pyr.levelData(lvl)) mean += texel.zMean;
                mean /= static_cast<double>(pyr.width(lvl)) * pyr.height(lvl);
                wrongMean += std::abs(mean - (1.0 - 1.0 / (static_cast<double>(w) * h))) > 1e-5;
            }
        }
        CHECK(missed == 0u);
        CHECK(wrongMean == 0u);
    }
}

TEST_CASE("B6: a pixel out of its cascade gets the shadows of the next one") {
    const auto sess = makeSession();
    for (uint32_t tight : {0u, 1u}) {
        const cynsm::test::TightCascade t(tight);
        for (Backend b : kBackends) {
            CAPTURE(tight);
            CAPTURE(std::string(cynsm::backendName(b)));
            const auto out = evaluate(sess, t.frame, b);
            const auto expected = evaluate(sess, t.other, b);
            uint32_t wrong = 0u;
            for (size_t i = 0; i < out.size(); ++i) wrong += t.outOfTight[i] != 0u && out[i] != expected[i];
            CHECK(wrong == 0u);
        }
    }
}

TEST_CASE("B6: past the last cascade a pixel is lit, unless it faces away from the light") {
    const auto sess = makeSession();
    const auto frame = cynsm::test::renderPastLastCascade();
    for (Backend b : kBackends) {
        CAPTURE(std::string(cynsm::backendName(b)));
        const auto out = evaluate(sess, frame, b);
        uint32_t wrong = 0u;
        for (size_t i = 0; i < out.size(); ++i) {
            if (std::abs(frame.worldPos[i].x) <= 0.5f && std::abs(frame.worldPos[i].y) <= 0.5f) continue;
            wrong += out[i] != (((i / frame.width) % 2u == 1u) ? 0.0f : 1.0f);
        }
        CHECK(wrong == 0u);
    }
}

TEST_CASE("B7: a spot light lights nothing out of its cone") {
    const auto sess = makeSession();
    const cynsm::test::SpotCone c;
    REQUIRE(c.outCount > 500u);
    REQUIRE(c.outOfCone.size() - c.outCount > 500u);
    for (Backend b : kBackends) {
        CAPTURE(std::string(cynsm::backendName(b)));
        CHECK(c.countWrong(evaluate(sess, c.frame, b), evaluate(sess, c.withoutCone, b)) == 0u);
    }

    cynsm::LightDesc light = c.frame.light;
    for (float bad : {1.0f, -1.5f, std::numeric_limits<float>::quiet_NaN()}) {
        light.spotOuterCos = bad;
        CHECK_FALSE(cynsm::validateLightDesc(light).ok());
    }
    CHECK(cynsm::LightDesc{}.spotOuterCos == 0.0f); // no cone unless the host asks for one
}
