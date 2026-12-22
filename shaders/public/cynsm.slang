// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module for CyNSM (Cy Neural Shadow Map).
// Usage in engine shaders:
//   import cynnl;
//   import cynsm;
//
// Compiled with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name

module cynsm;

import cynnl;

public static const uint CYNSM_FEATURE_DIM = 32u;
public static const uint CYNSM_MAX_CASCADES = 4u;
public static const uint CYNSM_PYRAMID_LEVELS = 5u;

public static const uint CYNSM_LIGHT_DIRECTIONAL_CSM = 0u;
public static const uint CYNSM_LIGHT_SPOT_PERSPECTIVE = 1u;

public static const uint CYNSM_OUTPUT_DIRECT_VISIBILITY = 0u;
public static const uint CYNSM_OUTPUT_HYBRID_FILTER = 1u;

public static const uint CYNSM_BACKEND_NEURAL = 0u;
public static const uint CYNSM_BACKEND_ANALYTICAL_PCSS = 1u;
public static const uint CYNSM_BACKEND_PCF16 = 2u;
public static const uint CYNSM_BACKEND_HARD_SM = 3u;

// Mirrors cynsm::CascadeDesc (112 bytes, scalar layout)
public struct CynsmCascadeDesc {
    public float worldToLightClip[16];
    public float splitNear;
    public float splitFar;
    public float texelWorldSize;
    public float depthRange;
    public float zNear;
    public float zFar;
    public uint width;
    public uint height;
    public float uvMinX; // rect of the cascade in its shadow map: no filter reads outside of it
    public float uvMinY;
    public float uvScaleX;
    public float uvScaleY;
};

// Mirrors cynsm::LightDesc (500 bytes, scalar layout). Distances are in the host's units.
public struct CynsmLightDesc {
    public uint type;
    public uint cascadeCount;
    public float lightAngularRadius;
    public float lightWorldRadius;
    public float dirToLightX;
    public float dirToLightY;
    public float dirToLightZ;
    public float cascadeBlendFraction;
    public float worldPosX;
    public float worldPosY;
    public float worldPosZ;
    public float spotOuterCos; // cosine of the half-angle of a spot cone, dark outside; 0 = no cone
    public CynsmCascadeDesc cascades[4];
    public float unitsPerMeter; // units of the host's world in one meter (1 = meters)
};

// Mirrors cynsm::FeatureNormalization (272 bytes)
public struct CynsmFeatureNorm {
    public float mean[32];
    public float invStd[32];
    public uint enabled;
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

// The features and the filters work in meters: the distances below are converted from the host's units.
public struct CynsmShadowProjection {
    public float u;
    public float v;
    public float localU;
    public float localV;
    public float receiverDepth;
    public float texelWorldSize;
    public float depthRange;
    public float lightAngularRadius;
    public uint cascadeIndex;
    public bool inside;
    public float4 mapRect; // rect of the cascade in its shadow map (min u, min v, max u, max v)
};

public struct CynsmCascadeSelection {
    public uint primaryIndex;
    public uint secondaryIndex;
    public float blendFactor;
};

// The cascades a pixel reads (cynsm::CascadeLookup).
public struct CynsmCascadeLookup {
    public CynsmShadowProjection primary;   // inside == false: no cascade covers the pixel
    public CynsmShadowProjection secondary; // meaningful when blendFactor > 0
    public float blendFactor;               // part of the secondary in the result
};

public float4 cynsmMulMat4Point(float m[16], float3 p) {
    return float4(
        m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
        m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15]
    );
}

public float3 cynsmSafeNormalize(float3 v) {
    float len = length(v);
    return (len > 1e-8) ? (v / len) : float3(0.0, 1.0, 0.0);
}

public float3 cynsmDirectionToLight(CynsmLightDesc light, float3 worldPos) {
    if (light.type == CYNSM_LIGHT_DIRECTIONAL_CSM) {
        return cynsmSafeNormalize(float3(light.dirToLightX, light.dirToLightY, light.dirToLightZ));
    }
    return cynsmSafeNormalize(float3(light.worldPosX, light.worldPosY, light.worldPosZ) - worldPos);
}

// False out of the cone of a spot light (spotOuterCos), whose axis is the one of its shadow map.
public bool cynsmInsideSpotCone(CynsmLightDesc light, float3 worldPos) {
    if (light.type != CYNSM_LIGHT_SPOT_PERSPECTIVE || light.spotOuterCos <= 0.0) {
        return true;
    }
    // The last row of a perspective matrix is its forward axis, up to a scale
    float3 axis = float3(light.cascades[0].worldToLightClip[12], light.cascades[0].worldToLightClip[13],
                         light.cascades[0].worldToLightClip[14]);
    float3 toPoint = worldPos - float3(light.worldPosX, light.worldPosY, light.worldPosZ);
    return dot(axis, toPoint) >= light.spotOuterCos * length(axis) * length(toPoint);
}

// Factor from the host's units to meters.
public float cynsmMetersPerUnit(CynsmLightDesc light) {
    return 1.0 / light.unitsPerMeter;
}

public float cynsmLinearizeLightDepth(float clipZ, float zNear, float zFar, uint lightType) {
    if (lightType == CYNSM_LIGHT_DIRECTIONAL_CSM) {
        return clipZ;
    }
    float denom = max(zFar - clipZ * (zFar - zNear), 1e-6);
    float linearDist = (zNear * zFar) / denom;
    return (linearDist - zNear) / max(zFar - zNear, 1e-6);
}

public CynsmShadowProjection cynsmProjectToCascade(CynsmLightDesc light, uint cascadeIdx, float3 worldPos) {
    CynsmShadowProjection proj;
    uint idx = min(cascadeIdx, max(light.cascadeCount, 1u) - 1u);
    CynsmCascadeDesc c = light.cascades[idx];
    proj.cascadeIndex = idx;
    float2 mapMin = float2(c.uvMinX, c.uvMinY);
    float2 mapMax = mapMin + float2(c.uvScaleX, c.uvScaleY); // a negative scale flips the axis
    proj.mapRect = float4(min(mapMin, mapMax), max(mapMin, mapMax));
    float toMeters = cynsmMetersPerUnit(light);
    proj.depthRange = c.depthRange * toMeters;
    proj.u = 0.0;
    proj.v = 0.0;
    proj.localU = 0.0;
    proj.localV = 0.0;
    proj.receiverDepth = 0.0;
    proj.texelWorldSize = c.texelWorldSize * toMeters;
    proj.lightAngularRadius = light.lightAngularRadius;
    proj.inside = false;

    float4 clip = cynsmMulMat4Point(c.worldToLightClip, worldPos);
    if (clip.w <= 1e-6 || !isfinite(clip.w)) {
        return proj;
    }

    float invW = 1.0 / clip.w;
    float ndcX = clip.x * invW;
    float ndcY = clip.y * invW;
    float ndcZ = clip.z * invW;

    proj.localU = 0.5 * ndcX + 0.5;
    proj.localV = 0.5 * ndcY + 0.5;
    proj.u = c.uvMinX + proj.localU * c.uvScaleX;
    proj.v = c.uvMinY + proj.localV * c.uvScaleY;
    proj.receiverDepth = cynsmLinearizeLightDepth(ndcZ, c.zNear, c.zFar, light.type);

    if (light.type == CYNSM_LIGHT_SPOT_PERSPECTIVE) {
        float3 lPos = float3(light.worldPosX, light.worldPosY, light.worldPosZ);
        float dist = max(length(lPos - worldPos), c.zNear);
        float refDist = max(0.5 * (c.zNear + c.zFar), c.zNear);
        proj.texelWorldSize = c.texelWorldSize * toMeters * (dist / refDist);
        proj.lightAngularRadius = atan2(max(light.lightWorldRadius, 0.0), dist);
    }

    proj.inside = (proj.localU >= 0.0 && proj.localU <= 1.0 &&
                   proj.localV >= 0.0 && proj.localV <= 1.0 &&
                   proj.receiverDepth >= 0.0 && proj.receiverDepth <= 1.0);
    return proj;
}

public CynsmCascadeSelection cynsmSelectCascade(CynsmLightDesc light, float linearViewDepth) {
    CynsmCascadeSelection sel;
    sel.primaryIndex = 0u;
    sel.secondaryIndex = 0u;
    sel.blendFactor = 0.0;

    if (light.cascadeCount <= 1u || light.type == CYNSM_LIGHT_SPOT_PERSPECTIVE) {
        return sel;
    }

    uint chosen = light.cascadeCount - 1u;
    for (uint i = 0u; i < light.cascadeCount; ++i) {
        if (linearViewDepth <= light.cascades[i].splitFar) {
            chosen = i;
            break;
        }
    }
    sel.primaryIndex = chosen;
    sel.secondaryIndex = chosen;

    if (chosen + 1u < light.cascadeCount && light.cascadeBlendFraction > 1e-4) {
        float sNear = light.cascades[chosen].splitNear;
        float sFar = light.cascades[chosen].splitFar;
        float span = max(sFar - sNear, 1e-4);
        float blendWidth = span * light.cascadeBlendFraction;
        float blendStart = sFar - blendWidth;
        if (linearViewDepth > blendStart) {
            float t = clamp((linearViewDepth - blendStart) / max(blendWidth, 1e-4), 0.0, 1.0);
            sel.secondaryIndex = chosen + 1u;
            sel.blendFactor = t * t * (3.0 - 2.0 * t);
        }
    }
    return sel;
}

// Projects a pixel into the cascades it reads: the one cynsmSelectCascade() picks or, when the pixel is out
// of its map, the first of the next ones that covers it; and the one it blends into, if it covers the pixel.
public CynsmCascadeLookup cynsmProjectToCascades(CynsmLightDesc light, float linearViewDepth, float3 worldPos) {
    CynsmCascadeSelection sel = cynsmSelectCascade(light, linearViewDepth);
    CynsmCascadeLookup r;
    r.primary = cynsmProjectToCascade(light, sel.primaryIndex, worldPos);
    r.secondary = r.primary;
    r.blendFactor = 0.0;
    if (!r.primary.inside) {
        for (uint c = sel.primaryIndex + 1u; c < light.cascadeCount && !r.primary.inside; ++c) {
            r.primary = cynsmProjectToCascade(light, c, worldPos);
        }
    } else if (sel.blendFactor > 1e-4 && sel.secondaryIndex != sel.primaryIndex) {
        r.secondary = cynsmProjectToCascade(light, sel.secondaryIndex, worldPos);
        if (r.secondary.inside) r.blendFactor = sel.blendFactor;
    }
    return r;
}

public float cynsmSmoothstep01(float edge0, float edge1, float x) {
    float t = clamp((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

public float cynsmCompressSignedDelta(float deltaMeters, float scaleMeters) {
    float s = max(scaleMeters, 1e-5);
    return deltaMeters / (abs(deltaMeters) + s);
}

public float cynsmChebyshevVis(float zRec, float zMean, float zMeanSq, float minVar) {
    if (zRec <= zMean) {
        return 1.0;
    }
    float variance = max(zMeanSq - zMean * zMean, minVar);
    float d = zRec - zMean;
    return variance / (variance + d * d);
}

public uint cynsmMipDim(uint baseDim, uint mip) {
    return max(1u, baseDim >> mip);
}

// Texels [x, y] of an axis inside [lo, hi]; the one at its center when it holds none. The margin
// absorbs the rounding of lo * size.
int2 cynsmTexelRange(float lo, float hi, uint size) {
    int first = int(ceil(lo * float(size) - 0.01));
    int last = int(floor(hi * float(size) + 0.01)) - 1;
    if (last < first) {
        first = int(floor(0.5 * (lo + hi) * float(size)));
        last = first;
    }
    return clamp(int2(first, last), 0, int(size) - 1);
}

// Texels of a mip a filter may read for the cascade of `mapRect`: (x0, y0, x1, y1), both ends included.
public int4 cynsmTexelRect(float4 mapRect, uint baseW, uint baseH, uint mip) {
    int2 xs = cynsmTexelRange(mapRect.x, mapRect.z, cynsmMipDim(baseW, mip));
    int2 ys = cynsmTexelRange(mapRect.y, mapRect.w, cynsmMipDim(baseH, mip));
    return int4(xs.x, ys.x, xs.y, ys.y);
}

public float4 cynsmFetchPyramid(Texture2DArray<float4> pyr, uint cascade, uint mip, int4 texels, int x, int y) {
    int2 c = clamp(int2(x, y), texels.xy, texels.zw);
    return pyr.Load(int4(c, int(cascade), int(mip)));
}

public float4 cynsmFetchPyramid(Texture2DArray<float4> pyr, uint cascade, uint mip,
                                uint baseW, uint baseH, int x, int y) {
    return cynsmFetchPyramid(pyr, cascade, mip, cynsmTexelRect(float4(0.0, 0.0, 1.0, 1.0), baseW, baseH, mip), x, y);
}

public float4 cynsmSamplePyramidBilinear(Texture2DArray<float4> pyr, uint cascade, uint mip,
                                         uint baseW, uint baseH, float u, float v) {
    return cynsmSamplePyramidBilinear(pyr, cascade, mip, baseW, baseH, u, v, float4(0.0, 0.0, 1.0, 1.0));
}

public float4 cynsmSamplePyramidBilinear(Texture2DArray<float4> pyr, uint cascade, uint mip,
                                         uint baseW, uint baseH, float u, float v, float4 mapRect) {
    int4 texels = cynsmTexelRect(mapRect, baseW, baseH, mip);
    uint mw = cynsmMipDim(baseW, mip);
    uint mh = cynsmMipDim(baseH, mip);
    float fx = clamp(u, 0.0, 1.0) * float(mw) - 0.5;
    float fy = clamp(v, 0.0, 1.0) * float(mh) - 0.5;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);

    float4 t00 = cynsmFetchPyramid(pyr, cascade, mip, texels, x0, y0);
    float4 t10 = cynsmFetchPyramid(pyr, cascade, mip, texels, x0 + 1, y0);
    float4 t01 = cynsmFetchPyramid(pyr, cascade, mip, texels, x0, y0 + 1);
    float4 t11 = cynsmFetchPyramid(pyr, cascade, mip, texels, x0 + 1, y0 + 1);

    float4 top = lerp(t00, t10, tx);
    float4 bot = lerp(t01, t11, tx);
    return lerp(top, bot, ty);
}

// Deterministic L0 soft-comparison tap (1 cache-friendly fetch per tap, matches features.cpp)
float cynsmSampleL0SoftVis(Texture2DArray<float4> pyr, uint cascade, uint baseW, uint baseH, int4 texels,
                           float su, float sv, float receiverDepth, float depthRange,
                           float fineScale, float slopeBiasMeters) {
    int sx = int(floor(clamp(su, 0.0, 1.0) * float(baseW)));
    int sy = int(floor(clamp(sv, 0.0, 1.0) * float(baseH)));
    float zSm = cynsmFetchPyramid(pyr, cascade, 0u, texels, sx, sy).x;
    return 1.0 - cynsmSmoothstep01(0.0, 0.65 * fineScale, (receiverDepth - zSm) * depthRange - slopeBiasMeters);
}

// Extracts the exact 32-float multi-scale Shadow Map feature vector (bit-aligned with CPU features.cpp).
// linearViewDepth is in meters, like the distances of proj (host units * cynsmMetersPerUnit(light)).
public void cynsmExtractFeatures(
    CynsmShadowProjection proj,
    Texture2DArray<float4> pyr,
    uint baseW,
    uint baseH,
    float ndotl,
    float linearViewDepth,
    out float features[32])
{
    float clNdotl = clamp(isfinite(ndotl) ? ndotl : 0.0, 0.0, 1.0);
    float w0 = float(baseW);
    float h0 = float(baseH);
    float u = clamp(proj.u, 0.0, 1.0);
    float v = clamp(proj.v, 0.0, 1.0);

    int4 texels0 = cynsmTexelRect(proj.mapRect, baseW, baseH, 0u);

    float texX = u * w0 - 0.5;
    float texY = v * h0 - 0.5;
    int ix = int(floor(texX + 0.5));
    int iy = int(floor(texY + 0.5));
    float fx = clamp(texX - float(ix), -0.5, 0.5);
    float fy = clamp(texY - float(iy), -0.5, 0.5);

    float depthRange = max(proj.depthRange, 1e-3);
    float texelMeters = max(proj.texelWorldSize, 1e-4);
    float fineScale = max(texelMeters * 1.5, 0.02);
    float coarseScale = max(texelMeters * 16.0, 0.5);

    float sinTheta = sqrt(max(1.0 - clNdotl * clNdotl, 0.0));
    float tanTheta = sinTheta / max(clNdotl, 0.08);
    float slopeStepMeters = texelMeters * tanTheta;
    float slopeBiasMeters = min(1.35 * slopeStepMeters + 0.002, 0.25 * depthRange);
    float slopeBiasNorm = slopeBiasMeters / depthRange;
    float minVar = max((slopeBiasNorm * slopeBiasNorm) * 0.25, 1e-7);

    float localBlockerSum = 0.0;
    float localBlockerDistSum = 0.0;
    float localBlockerWeightSum = 0.0;

    uint tapIdx = 0u;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float zSm = cynsmFetchPyramid(pyr, proj.cascadeIndex, 0u, texels0, ix + dx, iy + dy).x;
            float deltaMeters = (proj.receiverDepth - zSm) * depthRange;
            features[tapIdx++] = cynsmCompressSignedDelta(deltaMeters, fineScale);

            float wBlock = cynsmSmoothstep01(0.0, fineScale, deltaMeters - slopeBiasMeters);
            localBlockerSum += wBlock;
            if (deltaMeters > slopeBiasMeters) {
                localBlockerDistSum += deltaMeters * wBlock;
                localBlockerWeightSum += wBlock;
            }
        }
    }

    features[9] = fx;
    features[10] = fy;
    features[11] = clNdotl;
    features[12] = cynsmCompressSignedDelta(slopeStepMeters, fineScale);
    features[13] = clamp(proj.lightAngularRadius / 0.15, 0.0, 1.0);
    features[14] = clamp(log2(1.0 + texelMeters * 100.0) / 8.0, 0.0, 1.0);
    features[15] = clamp(log2(1.0 + max(linearViewDepth, 0.0)) / 8.0, 0.0, 1.0);

    float zBiased = proj.receiverDepth - slopeBiasNorm;
    float blockerDistAcc = localBlockerDistSum;
    float blockerWeightAcc = localBlockerWeightSum;

    for (uint lvl = 1u; lvl <= 3u; ++lvl) {
        float4 s = cynsmSamplePyramidBilinear(pyr, proj.cascadeIndex, lvl, baseW, baseH, u, v, proj.mapRect);
        float dMinMeters = (proj.receiverDepth - s.x) * depthRange;
        float dMeanMeters = (proj.receiverDepth - s.y) * depthRange;
        float var = max(s.z - s.y * s.y, 0.0);
        float stdMeters = sqrt(var) * depthRange;
        float cheb = cynsmChebyshevVis(zBiased, s.y, s.z, minVar);

        uint baseIdx = 16u + (lvl - 1u) * 4u;
        features[baseIdx + 0u] = cynsmCompressSignedDelta(dMinMeters, coarseScale);
        features[baseIdx + 1u] = cynsmCompressSignedDelta(dMeanMeters, coarseScale);
        features[baseIdx + 2u] = cynsmCompressSignedDelta(stdMeters, coarseScale);
        features[baseIdx + 3u] = cheb;

        if (dMinMeters > slopeBiasMeters) {
            float lvlW = (lvl == 1u) ? 2.0 : ((lvl == 2u) ? 1.0 : 0.6);
            float estD = max(dMeanMeters, 0.85 * dMinMeters);
            if (estD > slopeBiasMeters) {
                blockerDistAcc += estD * lvlW;
                blockerWeightAcc += lvlW;
            }
        }
    }

    if (blockerWeightAcc <= 1e-4) {
        float4 s4 = cynsmSamplePyramidBilinear(pyr, proj.cascadeIndex, 4u, baseW, baseH, u, v, proj.mapRect);
        float dMin4 = (proj.receiverDepth - s4.x) * depthRange;
        if (dMin4 > slopeBiasMeters) {
            blockerDistAcc += 0.85 * dMin4;
            blockerWeightAcc += 1.0;
        }
    }

    float pyrBlockerMeters = (blockerWeightAcc > 1e-4) ? (blockerDistAcc / blockerWeightAcc) : 0.0;
    features[28] = localBlockerSum * (1.0 / 9.0);

    float tanAlpha = tan(clamp(proj.lightAngularRadius, 0.0, 0.5));
    float estPenumbraTexels = clamp((pyrBlockerMeters * tanAlpha) / texelMeters, 0.0, 32.0);
    features[29] = clamp(log2(1.0 + estPenumbraTexels) / 5.0, 0.0, 1.0);

    float rOuter = clamp(estPenumbraTexels, 0.65, 14.0);
    float rInner = 0.45 * rOuter;
    float invW0 = 1.0 / w0;
    float invH0 = 1.0 / h0;
    float diag = 0.70710678;

    float outerVis = 0.125 * (
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u + rOuter * invW0, v, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u - rOuter * invW0, v, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u, v + rOuter * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u, v - rOuter * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u + rOuter * diag * invW0, v + rOuter * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u - rOuter * diag * invW0, v + rOuter * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u + rOuter * diag * invW0, v - rOuter * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u - rOuter * diag * invW0, v - rOuter * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters)
    );

    float innerVis = 0.2 * (
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u, v, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u + rInner * diag * invW0, v + rInner * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u - rInner * diag * invW0, v + rInner * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u + rInner * diag * invW0, v - rInner * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters) +
        cynsmSampleL0SoftVis(pyr, proj.cascadeIndex, baseW, baseH, texels0, u - rInner * diag * invW0, v - rInner * diag * invH0, proj.receiverDepth, depthRange, fineScale, slopeBiasMeters)
    );

    features[30] = clamp(0.5 * (innerVis + outerVis), 0.0, 1.0);
    features[31] = clamp(innerVis - outerVis, -1.0, 1.0);
}

public void cynsmApplyNormalization(inout float features[32], CynsmFeatureNorm norm) {
    for (uint i = 0u; i < 32u; ++i) {
        float x = isfinite(features[i]) ? features[i] : 0.0;
        if (norm.enabled != 0u) {
            x = (x - norm.mean[i]) * norm.invStd[i];
            x = isfinite(x) ? x : 0.0;
        }
        features[i] = x;
    }
}

public float cynsmCombineHybrid(float directVis, float penumbraWeight, float contactFactor, float adaptiveVis) {
    float blended = directVis * (1.0 - 0.5 * penumbraWeight) + adaptiveVis * (0.5 * penumbraWeight);
    float contactScale = 0.5 + 0.5 * contactFactor;
    return clamp(blended * contactScale, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Analytical fallback: Hard SM, PCF 16-tap Vogel Disk, PCSS 16+16 taps
// ---------------------------------------------------------------------------
float cynsmInterleavedGradientNoise(uint x, uint y) {
    float v = 52.9829189 * frac(0.06711056 * float(x) + 0.00583715 * float(y));
    return frac(v);
}

float2 cynsmVogelDisk(uint idx, uint count, float phi) {
    float r = sqrt((float(idx) + 0.5) / float(count));
    float theta = float(idx) * 2.39996322972865332 + phi;
    return float2(r * cos(theta), r * sin(theta));
}

public float cynsmAnalyticalBias(CynsmShadowProjection proj, float ndotl) {
    float cl = clamp(ndotl, 0.0, 1.0);
    float sinT = sqrt(max(1.0 - cl * cl, 0.0));
    float tanT = min(sinT / max(cl, 0.05), 8.0);
    float biasMeters = proj.texelWorldSize * (0.75 + 1.25 * tanT);
    return biasMeters / max(proj.depthRange, 1e-3);
}

public float cynsmEvalHardSm(CynsmShadowProjection proj, Texture2DArray<float4> pyr,
                             uint baseW, uint baseH, float ndotl) {
    if (!proj.inside) return 1.0;
    if (ndotl <= 0.0) return 0.0;
    int tx = int(floor(proj.u * float(baseW)));
    int ty = int(floor(proj.v * float(baseH)));
    int4 texels = cynsmTexelRect(proj.mapRect, baseW, baseH, 0u);
    float zSm = cynsmFetchPyramid(pyr, proj.cascadeIndex, 0u, texels, tx, ty).x;
    float bias = cynsmAnalyticalBias(proj, ndotl);
    return (proj.receiverDepth - bias <= zSm) ? 1.0 : 0.0;
}

public float cynsmEvalPcf16(CynsmShadowProjection proj, Texture2DArray<float4> pyr,
                            uint baseW, uint baseH, float ndotl, uint px, uint py,
                            float radiusTexels) {
    if (!proj.inside) return 1.0;
    if (ndotl <= 0.0) return 0.0;
    float invW = 1.0 / float(baseW);
    float invH = 1.0 / float(baseH);
    float bias = cynsmAnalyticalBias(proj, ndotl);
    float phi = cynsmInterleavedGradientNoise(px, py) * 6.28318530717958648;
    int4 texels = cynsmTexelRect(proj.mapRect, baseW, baseH, 0u);
    float lit = 0.0;
    [ForceUnroll]
    for (uint i = 0u; i < 16u; ++i) {
        float2 off = cynsmVogelDisk(i, 16u, phi);
        float su = clamp(proj.u + off.x * radiusTexels * invW, 0.0, 1.0);
        float sv = clamp(proj.v + off.y * radiusTexels * invH, 0.0, 1.0);
        int tx = int(floor(su * float(baseW)));
        int ty = int(floor(sv * float(baseH)));
        float zSm = cynsmFetchPyramid(pyr, proj.cascadeIndex, 0u, texels, tx, ty).x;
        lit += (proj.receiverDepth - bias <= zSm) ? 1.0 : 0.0;
    }
    return lit * (1.0 / 16.0);
}

public float cynsmEvalAnalyticalPcss(CynsmShadowProjection proj, Texture2DArray<float4> pyr,
                                     uint baseW, uint baseH, float ndotl, uint px, uint py) {
    if (!proj.inside) return 1.0;
    if (ndotl <= 0.0) return 0.0;
    float invW = 1.0 / float(baseW);
    float invH = 1.0 / float(baseH);
    float bias = cynsmAnalyticalBias(proj, ndotl);
    float phi = cynsmInterleavedGradientNoise(px, py) * 6.28318530717958648;
    float tanAlpha = tan(clamp(proj.lightAngularRadius, 0.0, 0.5));
    float searchRadius = clamp((4.0 * tanAlpha) / max(proj.texelWorldSize, 1e-4), 2.0, 16.0);

    int4 texels = cynsmTexelRect(proj.mapRect, baseW, baseH, 0u);
    float blockerSum = 0.0;
    uint blockerCount = 0u;
    [ForceUnroll]
    for (uint i = 0u; i < 16u; ++i) {
        float2 off = cynsmVogelDisk(i, 16u, phi);
        float su = clamp(proj.u + off.x * searchRadius * invW, 0.0, 1.0);
        float sv = clamp(proj.v + off.y * searchRadius * invH, 0.0, 1.0);
        int tx = int(floor(su * float(baseW)));
        int ty = int(floor(sv * float(baseH)));
        float zSm = cynsmFetchPyramid(pyr, proj.cascadeIndex, 0u, texels, tx, ty).x;
        if (zSm < proj.receiverDepth - bias) {
            blockerSum += zSm;
            blockerCount++;
        }
    }
    if (blockerCount == 0u) {
        return 1.0;
    }
    float avgBlocker = blockerSum / float(blockerCount);
    float blockerDistMeters = max(proj.receiverDepth - avgBlocker, 0.0) * proj.depthRange;
    float penumbraTex = clamp((blockerDistMeters * tanAlpha) / max(proj.texelWorldSize, 1e-4), 0.5, 18.0);
    return cynsmEvalPcf16(proj, pyr, baseW, baseH, ndotl, px, py, penumbraTex);
}
