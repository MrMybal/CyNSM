// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/projection.hpp"

#include <algorithm>
#include <cmath>

namespace cynsm {

float linearizeLightDepth(float clipZ, float zNear, float zFar, LightType type) noexcept {
    if (type == LightType::DirectionalCsm) {
        return clipZ;
    }
    const float denom = std::max(zFar - clipZ * (zFar - zNear), 1e-6f);
    const float linearDist = (zNear * zFar) / denom;
    return (linearDist - zNear) / std::max(zFar - zNear, 1e-6f);
}

Vec3 computeDirectionToLight(const LightDesc& light, const Vec3& worldPos) noexcept {
    if (light.type == LightType::DirectionalCsm) {
        return normalize(light.directionToLight);
    }
    return normalize(light.worldPosition - worldPos);
}

bool insideSpotCone(const LightDesc& light, const Vec3& worldPos) noexcept {
    if (light.type != LightType::SpotPerspective || light.spotOuterCos <= 0.0f) {
        return true;
    }
    // The last row of a perspective matrix is its forward axis, up to a scale
    const auto& m = light.cascades[0].worldToLightClip.m;
    const Vec3 axis{m[12], m[13], m[14]};
    const Vec3 toPoint = worldPos - light.worldPosition;
    return dot(axis, toPoint) >= light.spotOuterCos * length(axis) * length(toPoint);
}

ShadowProjection projectToCascade(const LightDesc& light,
                                  uint32_t cascadeIdx,
                                  const Vec3& worldPos) noexcept {
    ShadowProjection proj{};
    const uint32_t idx = std::min(cascadeIdx, std::max(light.cascadeCount, 1u) - 1u);
    const CascadeDesc& c = light.cascades[idx];
    proj.cascadeIndex = idx;
    const float toMeters = metersPerUnit(light);
    proj.depthRange = c.depthRange * toMeters;
    // A negative scale flips the axis
    proj.mapRect = {std::min(c.uvMinX, c.uvMinX + c.uvScaleX), std::min(c.uvMinY, c.uvMinY + c.uvScaleY),
                    std::max(c.uvMinX, c.uvMinX + c.uvScaleX), std::max(c.uvMinY, c.uvMinY + c.uvScaleY)};

    const Vec4 clip = c.worldToLightClip.mulPoint(worldPos);
    if (clip.w <= 1e-6f || !std::isfinite(clip.w)) {
        proj.inside = false;
        return proj;
    }

    const float invW = 1.0f / clip.w;
    const float ndcX = clip.x * invW;
    const float ndcY = clip.y * invW;
    const float ndcZ = clip.z * invW;

    proj.localU = 0.5f * ndcX + 0.5f;
    proj.localV = 0.5f * ndcY + 0.5f;
    proj.u = c.uvMinX + proj.localU * c.uvScaleX;
    proj.v = c.uvMinY + proj.localV * c.uvScaleY;
    proj.receiverDepth = linearizeLightDepth(ndcZ, c.zNear, c.zFar, light.type);

    if (light.type == LightType::SpotPerspective) {
        const float dist = std::max(length(light.worldPosition - worldPos), c.zNear);
        const float refDist = std::max(0.5f * (c.zNear + c.zFar), c.zNear);
        proj.texelWorldSize = c.texelWorldSize * toMeters * (dist / refDist);
        proj.lightAngularRadius = std::atan2(std::max(light.lightWorldRadius, 0.0f), dist);
    } else {
        proj.texelWorldSize = c.texelWorldSize * toMeters;
        proj.lightAngularRadius = light.lightAngularRadius;
    }

    proj.inside = (proj.localU >= 0.0f && proj.localU <= 1.0f &&
                   proj.localV >= 0.0f && proj.localV <= 1.0f &&
                   proj.receiverDepth >= 0.0f && proj.receiverDepth <= 1.0f);
    return proj;
}

CascadeSelection selectCascade(const LightDesc& light, float linearViewDepth) noexcept {
    CascadeSelection sel{};
    if (light.cascadeCount <= 1u || light.type == LightType::SpotPerspective) {
        sel.primaryIndex = 0u;
        sel.secondaryIndex = 0u;
        sel.blendFactor = 0.0f;
        return sel;
    }

    uint32_t chosen = light.cascadeCount - 1u;
    for (uint32_t i = 0u; i < light.cascadeCount; ++i) {
        if (linearViewDepth <= light.cascades[i].splitFar) {
            chosen = i;
            break;
        }
    }

    sel.primaryIndex = chosen;
    sel.secondaryIndex = chosen;
    sel.blendFactor = 0.0f;

    if (chosen + 1u < light.cascadeCount && light.cascadeBlendFraction > 1e-4f) {
        const float sNear = light.cascades[chosen].splitNear;
        const float sFar = light.cascades[chosen].splitFar;
        const float span = std::max(sFar - sNear, 1e-4f);
        const float blendWidth = span * light.cascadeBlendFraction;
        const float blendStart = sFar - blendWidth;
        if (linearViewDepth > blendStart) {
            const float t = std::clamp((linearViewDepth - blendStart) / std::max(blendWidth, 1e-4f), 0.0f, 1.0f);
            // Smoothstep transition between cascades
            sel.secondaryIndex = chosen + 1u;
            sel.blendFactor = t * t * (3.0f - 2.0f * t);
        }
    }
    return sel;
}

CascadeLookup projectToCascades(const LightDesc& light, float linearViewDepth, const Vec3& worldPos) noexcept {
    const CascadeSelection sel = selectCascade(light, linearViewDepth);
    CascadeLookup r{};
    r.primary = projectToCascade(light, sel.primaryIndex, worldPos);
    if (!r.primary.inside) {
        for (uint32_t c = sel.primaryIndex + 1u; c < light.cascadeCount && !r.primary.inside; ++c) {
            r.primary = projectToCascade(light, c, worldPos);
        }
        return r;
    }
    if (sel.blendFactor > 1e-4f && sel.secondaryIndex != sel.primaryIndex) {
        r.secondary = projectToCascade(light, sel.secondaryIndex, worldPos);
        if (r.secondary.inside) r.blendFactor = sel.blendFactor;
    }
    return r;
}

} // namespace cynsm
