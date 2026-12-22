// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"
#include "cynsm/core/pyramid.hpp"

#include <cstdint>

namespace cynsm {

// The features and the filters work in meters: the distances below are converted from the host's units.
struct ShadowProjection {
    float u = 0.0f;           // Shadow map U in [0, 1] (within cascade atlas rect)
    float v = 0.0f;           // Shadow map V in [0, 1]
    float localU = 0.0f;      // Local cascade U in [0, 1]
    float localV = 0.0f;      // Local cascade V in [0, 1]
    float receiverDepth = 0.0f;// Linearized depth in [0, 1] along cascade depthRange
    float texelWorldSize = 0.02f; // Meters
    float depthRange = 50.0f;     // Meters
    float lightAngularRadius = 0.035f;
    uint32_t cascadeIndex = 0u;
    bool inside = false;
    UvRect mapRect{};             // Rect of the cascade in its shadow map: nothing is read outside
};

struct CascadeSelection {
    uint32_t primaryIndex = 0u;
    uint32_t secondaryIndex = 0u;
    float blendFactor = 0.0f; // 0 = 100% primary, >0 blends smoothly into secondary
};

// Factor from the host's units to meters.
[[nodiscard]] inline float metersPerUnit(const LightDesc& light) noexcept { return 1.0f / light.unitsPerMeter; }

// The cascades a pixel reads.
struct CascadeLookup {
    ShadowProjection primary{};   // inside == false: no cascade covers the pixel
    ShadowProjection secondary{}; // Meaningful when blendFactor > 0
    float blendFactor = 0.0f;     // Part of the secondary in the result
};

// Linearizes a clip-space z in [0, 1] for a perspective light frustum [zNear, zFar] -> [0, 1].
[[nodiscard]] float linearizeLightDepth(float clipZ, float zNear, float zFar, LightType type) noexcept;

// Projects a world-space point into cascade `cascadeIdx` of `light`.
[[nodiscard]] ShadowProjection projectToCascade(const LightDesc& light,
                                                uint32_t cascadeIdx,
                                                const Vec3& worldPos) noexcept;

// Selects the primary CSM cascade (and optional smooth blend into primary + 1) from linear view depth.
[[nodiscard]] CascadeSelection selectCascade(const LightDesc& light, float linearViewDepth) noexcept;

// Projects a pixel into the cascades it reads: the one selectCascade() picks or, when the pixel is out of
// its map, the first of the next ones that covers it; and the one it blends into, if it covers the pixel.
[[nodiscard]] CascadeLookup projectToCascades(const LightDesc& light,
                                              float linearViewDepth,
                                              const Vec3& worldPos) noexcept;

// Computes unit direction from surface `worldPos` toward the light.
[[nodiscard]] Vec3 computeDirectionToLight(const LightDesc& light, const Vec3& worldPos) noexcept;

// False out of the cone of a spot light (LightDesc::spotOuterCos), whose axis is the one of its shadow map.
[[nodiscard]] bool insideSpotCone(const LightDesc& light, const Vec3& worldPos) noexcept;

} // namespace cynsm
