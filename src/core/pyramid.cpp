// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/pyramid.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cynsm {

namespace {

// Texels [first, last] of an axis inside [lo, hi]. The margin absorbs the rounding of lo * size.
void texelRange(float lo, float hi, uint32_t size, int32_t& first, int32_t& last) noexcept {
    const float s = static_cast<float>(size);
    first = static_cast<int32_t>(std::ceil(lo * s - 0.01f));
    last = static_cast<int32_t>(std::floor(hi * s + 0.01f)) - 1;
    if (last < first) {
        first = last = static_cast<int32_t>(std::floor(0.5f * (lo + hi) * s));
    }
    first = std::clamp(first, 0, static_cast<int32_t>(size) - 1);
    last = std::clamp(last, 0, static_cast<int32_t>(size) - 1);
}

// Texels of an axis of `size` texels under texel i of the next level, with the part each one takes in it.
// An even axis gives pairs. The 2c + 1 texels of an odd one are shared between c: each covers 2 + 1/c of
// them, so three, two of which it shares with its neighbours.
struct Footprint {
    uint32_t first = 0u;
    std::array<float, 3> weight{};
};

Footprint footprint(uint32_t i, uint32_t size) noexcept {
    if (size == 1u) return {0u, {1.0f, 0.0f, 0.0f}};
    if (size % 2u == 0u) return {2u * i, {0.5f, 0.5f, 0.0f}};
    const uint32_t c = size / 2u;
    const float inv = 1.0f / static_cast<float>(size);
    return {2u * i, {static_cast<float>(c - i) * inv, static_cast<float>(c) * inv, static_cast<float>(i + 1u) * inv}};
}

// Level texel (x, y) under which an axis of `prev` is odd: weighted mean, min and max of what it covers.
PyramidTexel reduceOdd(const Vector<PyramidTexel>& prev, uint32_t prevW, uint32_t prevH, uint32_t x, uint32_t y) noexcept {
    const Footprint fx = footprint(x, prevW);
    const Footprint fy = footprint(y, prevH);
    PyramidTexel out{1.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t j = 0u; j < 3u; ++j) {
        for (uint32_t i = 0u; i < 3u; ++i) {
            const float w = fx.weight[i] * fy.weight[j];
            if (w <= 0.0f) continue;
            const PyramidTexel& t = prev[static_cast<size_t>(fy.first + j) * prevW + fx.first + i];
            out.zMin = std::min(out.zMin, t.zMin);
            out.zMean += w * t.zMean;
            out.zMeanSq += w * t.zMeanSq;
            out.zMax = std::max(out.zMax, t.zMax);
        }
    }
    // The weights add up to 1 within rounding: a flat area stays exactly flat, without variance
    out.zMean = std::clamp(out.zMean, out.zMin, out.zMax);
    out.zMeanSq = std::clamp(out.zMeanSq, out.zMin * out.zMin, out.zMax * out.zMax);
    return out;
}

} // namespace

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

        const bool odd = (prevW > 1u && prevW % 2u != 0u) || (prevH > 1u && prevH % 2u != 0u);
        const auto& prev = levels_[lvl - 1u];
        auto& curr = levels_[lvl];
        cynnl::parallelFor(curH, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                const uint32_t sy0 = std::min(y * 2u, prevH - 1u);
                const uint32_t sy1 = std::min(y * 2u + 1u, prevH - 1u);
                for (uint32_t x = 0u; x < curW; ++x) {
                    if (odd) {
                        curr[static_cast<size_t>(y) * curW + x] = reduceOdd(prev, prevW, prevH, x, y);
                        continue;
                    }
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

TexelRect CpuShadowPyramid::texelRect(uint32_t level, const UvRect& rect) const noexcept {
    const uint32_t lvl = std::min(level, levelCount_ - 1u);
    TexelRect r{};
    texelRange(rect.minU, rect.maxU, widths_[lvl], r.x0, r.x1);
    texelRange(rect.minV, rect.maxV, heights_[lvl], r.y0, r.y1);
    return r;
}

PyramidTexel CpuShadowPyramid::fetchClamped(uint32_t level, int32_t x, int32_t y) const noexcept {
    return fetchClamped(level, x, y, texelRect(level, UvRect{}));
}

PyramidTexel CpuShadowPyramid::fetchClamped(uint32_t level, int32_t x, int32_t y, const TexelRect& rect) const noexcept {
    const uint32_t lvl = std::min(level, levelCount_ - 1u);
    const int32_t cx = std::clamp(x, rect.x0, rect.x1);
    const int32_t cy = std::clamp(y, rect.y0, rect.y1);
    return levels_[lvl][static_cast<size_t>(cy) * widths_[lvl] + static_cast<size_t>(cx)];
}

PyramidTexel CpuShadowPyramid::sampleBilinear(uint32_t level, float u, float v) const noexcept {
    return sampleBilinear(level, u, v, UvRect{});
}

PyramidTexel CpuShadowPyramid::sampleBilinear(uint32_t level, float u, float v, const UvRect& rect) const noexcept {
    const uint32_t lvl = std::min(level, levelCount_ - 1u);
    const TexelRect texels = texelRect(lvl, rect);
    const float w = static_cast<float>(widths_[lvl]);
    const float h = static_cast<float>(heights_[lvl]);
    const float fx = std::clamp(u, 0.0f, 1.0f) * w - 0.5f;
    const float fy = std::clamp(v, 0.0f, 1.0f) * h - 0.5f;
    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const PyramidTexel t00 = fetchClamped(lvl, x0, y0, texels);
    const PyramidTexel t10 = fetchClamped(lvl, x0 + 1, y0, texels);
    const PyramidTexel t01 = fetchClamped(lvl, x0, y0 + 1, texels);
    const PyramidTexel t11 = fetchClamped(lvl, x0 + 1, y0 + 1, texels);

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
