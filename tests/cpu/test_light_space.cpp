// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Units, atlases, cascades and cones of the light, on the CPU reference path.

#include <doctest/doctest.h>

#include "cynsm/core/cpu_session.hpp"
#include "../frame_variants.hpp"

#include <algorithm>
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
