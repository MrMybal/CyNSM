// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace cynsm {

// RGBA32F pyramid texel: stores exact min, mean, second moment E[z^2], and max depth.
struct PyramidTexel {
    float zMin = 1.0f;
    float zMean = 1.0f;
    float zMeanSq = 1.0f;
    float zMax = 1.0f;
};
static_assert(sizeof(PyramidTexel) == 16, "PyramidTexel must be 16 bytes (RGBA32F)");

// Multi-scale Shadow Map pyramid (L0..L4) stored in cynnl::Vector (tracks host allocator).
// Bit-identical to sm_pyramid_init.slang + sm_pyramid_down.slang.
class CpuShadowPyramid {
public:
    CpuShadowPyramid() = default;

    // Builds L0..L4 from a linear depth shadow map of size width x height (values in [0, 1]).
    [[nodiscard]] Status build(std::span<const float> depthMap, uint32_t width, uint32_t height);

    [[nodiscard]] bool valid() const noexcept { return levelCount_ > 0u; }
    [[nodiscard]] uint32_t levelCount() const noexcept { return levelCount_; }
    [[nodiscard]] uint32_t width(uint32_t level = 0u) const noexcept { return widths_[level]; }
    [[nodiscard]] uint32_t height(uint32_t level = 0u) const noexcept { return heights_[level]; }

    [[nodiscard]] std::span<const PyramidTexel> levelData(uint32_t level) const noexcept;

    // Point-samples texel (x, y) clamped to [0, w-1] x [0, h-1].
    [[nodiscard]] PyramidTexel fetchClamped(uint32_t level, int32_t x, int32_t y) const noexcept;

    // Bilinearly samples level `level` at normalized UV (u, v) in [0, 1]^2 (clamped to edge).
    [[nodiscard]] PyramidTexel sampleBilinear(uint32_t level, float u, float v) const noexcept;

private:
    uint32_t levelCount_ = 0u;
    std::array<uint32_t, kPyramidLevels> widths_{};
    std::array<uint32_t, kPyramidLevels> heights_{};
    std::array<Vector<PyramidTexel>, kPyramidLevels> levels_{};
};

} // namespace cynsm
