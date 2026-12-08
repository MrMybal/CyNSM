// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/pyramid.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>

namespace cynsm {

Status CpuShadowPyramid::build(std::span<const float> depthMap, uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "CpuShadowPyramid::build: width and height must be > 0");
    }
    if (depthMap.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "CpuShadowPyramid::build: depthMap span too small");
    }

    levelCount_ = kPyramidLevels;
    widths_[0] = width;
    heights_[0] = height;
    levels_[0].resize(static_cast<size_t>(width) * height);

    const uint32_t total0 = width * height;
    cynnl::parallelFor(total0, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            float z = depthMap[i];
            if (!std::isfinite(z)) {
                z = 1.0f;
            }
            z = std::clamp(z, 0.0f, 1.0f);
            levels_[0][i] = {z, z, z * z, z};
        }
    });

    for (uint32_t lvl = 1u; lvl < kPyramidLevels; ++lvl) {
        const uint32_t prevW = widths_[lvl - 1u];
        const uint32_t prevH = heights_[lvl - 1u];
        const uint32_t curW = std::max(1u, prevW >> 1u);
        const uint32_t curH = std::max(1u, prevH >> 1u);
        widths_[lvl] = curW;
        heights_[lvl] = curH;
        levels_[lvl].resize(static_cast<size_t>(curW) * curH);

        const auto& prev = levels_[lvl - 1u];
        auto& curr = levels_[lvl];
        cynnl::parallelFor(curH, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                const uint32_t sy0 = std::min(y * 2u, prevH - 1u);
                const uint32_t sy1 = std::min(y * 2u + 1u, prevH - 1u);
                for (uint32_t x = 0u; x < curW; ++x) {
                    const uint32_t sx0 = std::min(x * 2u, prevW - 1u);
                    const uint32_t sx1 = std::min(x * 2u + 1u, prevW - 1u);
                    const PyramidTexel& t00 = prev[static_cast<size_t>(sy0) * prevW + sx0];
                    const PyramidTexel& t10 = prev[static_cast<size_t>(sy0) * prevW + sx1];
                    const PyramidTexel& t01 = prev[static_cast<size_t>(sy1) * prevW + sx0];
                    const PyramidTexel& t11 = prev[static_cast<size_t>(sy1) * prevW + sx1];

                    PyramidTexel out{};
                    out.zMin = std::min(std::min(t00.zMin, t10.zMin), std::min(t01.zMin, t11.zMin));
                    out.zMean = 0.25f * (t00.zMean + t10.zMean + t01.zMean + t11.zMean);
                    out.zMeanSq = 0.25f * (t00.zMeanSq + t10.zMeanSq + t01.zMeanSq + t11.zMeanSq);
                    out.zMax = std::max(std::max(t00.zMax, t10.zMax), std::max(t01.zMax, t11.zMax));
                    curr[static_cast<size_t>(y) * curW + x] = out;
                }
            }
        }, 16u);
    }

    return Status::success();
}

std::span<const PyramidTexel> CpuShadowPyramid::levelData(uint32_t level) const noexcept {
    if (level >= levelCount_) {
        return {};
    }
    return levels_[level];
}

PyramidTexel CpuShadowPyramid::fetchClamped(uint32_t level, int32_t x, int32_t y) const noexcept {
    const uint32_t lvl = std::min(level, levelCount_ - 1u);
    const int32_t w = static_cast<int32_t>(widths_[lvl]);
    const int32_t h = static_cast<int32_t>(heights_[lvl]);
    const int32_t cx = std::clamp(x, 0, w - 1);
    const int32_t cy = std::clamp(y, 0, h - 1);
    return levels_[lvl][static_cast<size_t>(cy) * static_cast<size_t>(w) + static_cast<size_t>(cx)];
}

PyramidTexel CpuShadowPyramid::sampleBilinear(uint32_t level, float u, float v) const noexcept {
    const uint32_t lvl = std::min(level, levelCount_ - 1u);
    const float w = static_cast<float>(widths_[lvl]);
    const float h = static_cast<float>(heights_[lvl]);
    const float fx = std::clamp(u, 0.0f, 1.0f) * w - 0.5f;
    const float fy = std::clamp(v, 0.0f, 1.0f) * h - 0.5f;
    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const PyramidTexel t00 = fetchClamped(lvl, x0, y0);
    const PyramidTexel t10 = fetchClamped(lvl, x0 + 1, y0);
    const PyramidTexel t01 = fetchClamped(lvl, x0, y0 + 1);
    const PyramidTexel t11 = fetchClamped(lvl, x0 + 1, y0 + 1);

    auto bilerp = [tx, ty](float a, float b, float c, float d) noexcept {
        const float top = a + (b - a) * tx;
        const float bot = c + (d - c) * tx;
        return top + (bot - top) * ty;
    };

    return {
        bilerp(t00.zMin, t10.zMin, t01.zMin, t11.zMin),
        bilerp(t00.zMean, t10.zMean, t01.zMean, t11.zMean),
        bilerp(t00.zMeanSq, t10.zMeanSq, t01.zMeanSq, t11.zMeanSq),
        bilerp(t00.zMax, t10.zMax, t01.zMax, t11.zMax)
    };
}

} // namespace cynsm
