// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/test_scene.hpp"
#include "cynsm/core/projection.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>

namespace cynsm {

namespace {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;

bool intersectBox(const Vec3& ro, const Vec3& rd, const Vec3& bmin, const Vec3& bmax,
                  float tMax, float& outT, Vec3& outNormal) noexcept {
    float tmin = 0.0005f;
    float tmax = tMax;
    int hitAxis = -1;
    float hitSign = 0.0f;

    const float roA[3] = {ro.x, ro.y, ro.z};
    const float rdA[3] = {rd.x, rd.y, rd.z};
    const float mnA[3] = {bmin.x, bmin.y, bmin.z};
    const float mxA[3] = {bmax.x, bmax.y, bmax.z};

    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(rdA[axis]) < 1e-8f) {
            if (roA[axis] < mnA[axis] || roA[axis] > mxA[axis]) {
                return false;
            }
            continue;
        }
        const float invD = 1.0f / rdA[axis];
        float t0 = (mnA[axis] - roA[axis]) * invD;
        float t1 = (mxA[axis] - roA[axis]) * invD;
        float sgn = -1.0f;
        if (t0 > t1) {
            std::swap(t0, t1);
            sgn = 1.0f;
        }
        if (t0 > tmin) {
            tmin = t0;
            hitAxis = axis;
            hitSign = sgn;
        }
        tmax = std::min(tmax, t1);
        if (tmax < tmin) {
            return false;
        }
    }

    if (hitAxis < 0 || tmin >= tMax) {
        return false;
    }
    outT = tmin;
    outNormal = {
        hitAxis == 0 ? hitSign : 0.0f,
        hitAxis == 1 ? hitSign : 0.0f,
        hitAxis == 2 ? hitSign : 0.0f
    };
    return true;
}

bool intersectSphere(const Vec3& ro, const Vec3& rd, const Vec3& center, float radius,
                     float tMax, float& outT, Vec3& outNormal) noexcept {
    const Vec3 oc = ro - center;
    const float b = dot(oc, rd);
    const float c = dot(oc, oc) - radius * radius;
    const float disc = b * b - c;
    if (disc < 0.0f) {
        return false;
    }
    const float s = std::sqrt(disc);
    float t = -b - s;
    if (t < 0.0005f) {
        t = -b + s;
    }
    if (t < 0.0005f || t >= tMax) {
        return false;
    }
    outT = t;
    outNormal = normalize((ro + rd * t) - center);
    return true;
}

bool intersectCylinderY(const Vec3& ro, const Vec3& rd, const Vec3& base, float radius, float height,
                        float tMax, float& outT, Vec3& outNormal) noexcept {
    const float ox = ro.x - base.x;
    const float oz = ro.z - base.z;
    const float a = rd.x * rd.x + rd.z * rd.z;
    float bestT = tMax;
    Vec3 bestN{};
    bool hit = false;

    if (a > 1e-8f) {
        const float b = ox * rd.x + oz * rd.z;
        const float c = ox * ox + oz * oz - radius * radius;
        const float disc = b * b - a * c;
        if (disc >= 0.0f) {
            const float s = std::sqrt(disc);
            for (float cand : {(-b - s) / a, (-b + s) / a}) {
                if (cand >= 0.0005f && cand < bestT) {
                    const float y = ro.y + rd.y * cand;
                    if (y >= base.y && y <= base.y + height) {
                        bestT = cand;
                        const Vec3 p = ro + rd * cand;
                        bestN = normalize({p.x - base.x, 0.0f, p.z - base.z});
                        hit = true;
                    }
                }
            }
        }
    }

    // Top cap
    if (std::abs(rd.y) > 1e-8f) {
        const float tCap = (base.y + height - ro.y) / rd.y;
        if (tCap >= 0.0005f && tCap < bestT) {
            const float px = ro.x + rd.x * tCap - base.x;
            const float pz = ro.z + rd.z * tCap - base.z;
            if (px * px + pz * pz <= radius * radius) {
                bestT = tCap;
                bestN = {0.0f, 1.0f, 0.0f};
                hit = true;
            }
        }
    }

    if (hit) {
        outT = bestT;
        outNormal = bestN;
    }
    return hit;
}

void buildOrthonormalBasis(const Vec3& n, Vec3& t, Vec3& b) noexcept {
    const Vec3 up = (std::abs(n.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    t = normalize(cross(up, n));
    b = cross(n, t);
}

// Low-discrepancy R2 quasi-random sequence on unit disk (fast convergence at 128 SPP)
Vec2 r2DiskSample(uint32_t i, float jitterX, float jitterY) noexcept {
    constexpr double g = 1.32471795724474602596;
    constexpr double a1 = 1.0 / g;
    constexpr double a2 = 1.0 / (g * g);
    const double u1 = std::fmod(static_cast<double>(jitterX) + static_cast<double>(i + 1u) * a1, 1.0);
    const double u2 = std::fmod(static_cast<double>(jitterY) + static_cast<double>(i + 1u) * a2, 1.0);
    const float r = std::sqrt(static_cast<float>(u1));
    const float phi = kTwoPi * static_cast<float>(u2);
    return {r * std::cos(phi), r * std::sin(phi)};
}

} // namespace

ShadowTestScene::ShadowTestScene() {
    // 1. Grounded contact objects (sit flush at y = 0.0 for peter-panning & contact shadow tests)
    boxes_.push_back({{-1.35f, 0.0f, -0.45f}, {-0.55f, 0.85f, 0.35f}, SurfaceTag::GroundedObject});
    boxes_.push_back({{-0.35f, 0.0f, 0.65f}, {0.25f, 0.42f, 1.25f}, SurfaceTag::GroundedObject});
    spheres_.push_back({{0.85f, 0.45f, 0.70f}, 0.45f, SurfaceTag::GroundedObject});

    // 2. Thin fence posts (r=0.04m) + horizontal slatted grille (aliasing torture test on 256^2 / 512^2 SM)
    for (int i = 0; i < 6; ++i) {
        const float px = -2.2f + static_cast<float>(i) * 0.42f;
        cylinders_.push_back({{px, 0.0f, -1.75f}, 0.042f, 1.55f, SurfaceTag::ThinOccluder});
    }
    for (int s = 0; s < 4; ++s) {
        const float sy = 0.45f + static_cast<float>(s) * 0.30f;
        boxes_.push_back({{-2.30f, sy, -1.79f}, {0.05f, sy + 0.045f, -1.71f}, SurfaceTag::ThinOccluder});
    }

    // 3. Tall occluder obelisk + elevated arch & floating beam (progressive penumbra hard->soft)
    boxes_.push_back({{1.45f, 0.0f, -1.55f}, {1.95f, 3.60f, -1.05f}, SurfaceTag::TallOccluder});
    boxes_.push_back({{0.40f, 2.20f, -0.35f}, {2.25f, 2.52f, 0.15f}, SurfaceTag::TallOccluder}); // Elevated crossbar
    cylinders_.push_back({{2.05f, 0.0f, -0.10f}, 0.14f, 2.52f, SurfaceTag::TallOccluder});

    // 4. Grazing sloped ramp (tilted so its normal faces ~80 deg from hero light -> shadow acne torture test)
    const Vec3 rampNormal = normalize({-0.62f, 0.56f, -0.55f});
    Vec3 tU{}, tV{};
    buildOrthonormalBasis(rampNormal, tU, tV);
    ramp_.origin = {-2.25f, 0.35f, 1.25f};
    ramp_.normal = rampNormal;
    ramp_.tangentU = tU;
    ramp_.tangentV = tV;
    ramp_.halfU = 1.05f;
    ramp_.halfV = 1.05f;
    ramp_.tag = SurfaceTag::GrazingRamp;
}

CameraDesc ShadowTestScene::heroCamera() noexcept {
    CameraDesc c{};
    c.position = {4.3f, 3.35f, 4.9f};
    c.target = {-0.15f, 0.65f, -0.20f};
    c.up = {0.0f, 1.0f, 0.0f};
    c.fovYRad = 0.78539816f;
    c.zNear = 0.1f;
    c.zFar = 35.0f;
    return c;
}

CameraDesc ShadowTestScene::orbitCamera(float angleRad, float radius, float height) noexcept {
    CameraDesc c{};
    c.position = {radius * std::cos(angleRad), height, radius * std::sin(angleRad)};
    c.target = {-0.10f, 0.65f, -0.15f};
    c.up = {0.0f, 1.0f, 0.0f};
    c.fovYRad = 0.78539816f;
    c.zNear = 0.1f;
    c.zFar = 35.0f;
    return c;
}

ShadowTestScene::Hit ShadowTestScene::tracePrimary(const Vec3& ro, const Vec3& rd, float maxT) const noexcept {
    Hit best{};
    best.t = maxT;

    // Ground floor plane y = 0 inside [-9, 9]^2
    if (std::abs(rd.y) > 1e-7f) {
        const float tFloor = -ro.y / rd.y;
        if (tFloor >= 0.0005f && tFloor < best.t) {
            const Vec3 p = ro + rd * tFloor;
            if (std::abs(p.x) <= 9.0f && std::abs(p.z) <= 9.0f) {
                best.t = tFloor;
                best.pos = p;
                best.normal = {0.0f, 1.0f, 0.0f};
                best.tag = SurfaceTag::Floor;
                best.hit = true;
            }
        }
    }

    // Grazing ramp patch
    {
        const float denom = dot(rd, ramp_.normal);
        if (std::abs(denom) > 1e-7f) {
            const float tR = dot(ramp_.origin - ro, ramp_.normal) / denom;
            if (tR >= 0.0005f && tR < best.t) {
                const Vec3 p = ro + rd * tR;
                const Vec3 rel = p - ramp_.origin;
                const float u = dot(rel, ramp_.tangentU);
                const float v = dot(rel, ramp_.tangentV);
                if (std::abs(u) <= ramp_.halfU && std::abs(v) <= ramp_.halfV && p.y >= 0.0f) {
                    best.t = tR;
                    best.pos = p;
                    best.normal = (denom < 0.0f) ? ramp_.normal : -ramp_.normal;
                    best.tag = ramp_.tag;
                    best.hit = true;
                }
            }
        }
    }

    for (const auto& box : boxes_) {
        float t = 0.0f;
        Vec3 n{};
        if (intersectBox(ro, rd, box.bmin, box.bmax, best.t, t, n)) {
            best.t = t;
            best.pos = ro + rd * t;
            best.normal = n;
            best.tag = box.tag;
            best.hit = true;
        }
    }

    for (const auto& sph : spheres_) {
        float t = 0.0f;
        Vec3 n{};
        if (intersectSphere(ro, rd, sph.center, sph.radius, best.t, t, n)) {
            best.t = t;
            best.pos = ro + rd * t;
            best.normal = n;
            best.tag = sph.tag;
            best.hit = true;
        }
    }

    for (const auto& cyl : cylinders_) {
        float t = 0.0f;
        Vec3 n{};
        if (intersectCylinderY(ro, rd, cyl.base, cyl.radius, cyl.height, best.t, t, n)) {
            best.t = t;
            best.pos = ro + rd * t;
            best.normal = n;
            best.tag = cyl.tag;
            best.hit = true;
        }
    }

    return best;
}

bool ShadowTestScene::isOccluded(const Vec3& origin, const Vec3& dir, float maxDist) const noexcept {
    // Check boxes, spheres, cylinders, and ramp (skip floor self-hit for points above y=0)
    float t = 0.0f;
    Vec3 n{};
    for (const auto& box : boxes_) {
        if (intersectBox(origin, dir, box.bmin, box.bmax, maxDist, t, n)) {
            return true;
        }
    }
    for (const auto& sph : spheres_) {
        if (intersectSphere(origin, dir, sph.center, sph.radius, maxDist, t, n)) {
            return true;
        }
    }
    for (const auto& cyl : cylinders_) {
        if (intersectCylinderY(origin, dir, cyl.base, cyl.radius, cyl.height, maxDist, t, n)) {
            return true;
        }
    }
    const float denom = dot(dir, ramp_.normal);
    if (std::abs(denom) > 1e-7f) {
        const float tR = dot(ramp_.origin - origin, ramp_.normal) / denom;
        if (tR >= 0.001f && tR < maxDist) {
            const Vec3 p = origin + dir * tR;
            const Vec3 rel = p - ramp_.origin;
            if (std::abs(dot(rel, ramp_.tangentU)) <= ramp_.halfU &&
                std::abs(dot(rel, ramp_.tangentV)) <= ramp_.halfV && p.y >= 0.0f) {
                return true;
            }
        }
    }
    return false;
}

RenderedFrame ShadowTestScene::render(const CameraDesc& camera, const SceneRenderOptions& opts) const {
    RenderedFrame frame{};
    frame.width = opts.width;
    frame.height = opts.height;
    frame.camera = camera;

    const size_t nPix = static_cast<size_t>(opts.width) * opts.height;
    frame.worldPos.resize(nPix);
    frame.worldNormal.resize(nPix);
    frame.linearDepth.resize(nPix, 0.0f);
    frame.motionVectors.resize(nPix, {0.0f, 0.0f});
    frame.surfaceTags.resize(nPix, static_cast<uint8_t>(SurfaceTag::Sky));
    frame.contactMask.resize(nPix, 0u);
    frame.grazingMask.resize(nPix, 0u);
    frame.gtVisibility.resize(nPix, 1.0f);

    // 1. Setup LightDesc + CSM/Spot cascades
    LightDesc light{};
    light.type = opts.lightType;
    light.lightAngularRadius = opts.lightAngularRadius;
    light.lightWorldRadius = opts.lightWorldRadius;
    light.directionToLight = normalize(opts.directionToLight);
    light.worldPosition = opts.spotPosition;
    light.cascadeBlendFraction = 0.12f;

    if (opts.lightType == LightType::DirectionalCsm) {
        light.cascadeCount = std::clamp(opts.cascadeCount, 1u, kMaxCascades);
        const Vec3 lDir = light.directionToLight;
        const Vec3 sceneCenter{0.0f, 0.6f, 0.0f};
        const float zNear = 0.5f;
        const float zFar = 32.0f;
        const Vec3 lightEye = sceneCenter + lDir * 16.0f;
        const Mat4 lightView = Mat4::lookAtRH(lightEye, sceneCenter, {0.0f, 1.0f, 0.0f});

        // Cascade ortho half-extents and view depth splits
        const float extents[4] = {4.2f, 7.2f, 10.5f, 14.0f};
        const float splits[5] = {0.1f, 7.5f, 13.0f, 22.0f, 40.0f};

        for (uint32_t c = 0u; c < light.cascadeCount; ++c) {
            const float halfExt = (light.cascadeCount == 1u) ? 6.2f : extents[c];
            const Mat4 lightProj = Mat4::orthoZO(-halfExt, halfExt, -halfExt, halfExt, zNear, zFar);
            auto& cd = light.cascades[c];
            cd.worldToLightClip = Mat4::multiply(lightProj, lightView);
            cd.splitNear = (c == 0u) ? camera.zNear : splits[c];
            cd.splitFar = (c + 1u == light.cascadeCount) ? camera.zFar : splits[c + 1u];
            cd.texelWorldSize = (2.0f * halfExt) / static_cast<float>(opts.shadowMapRes);
            cd.depthRange = zFar - zNear;
            cd.zNear = zNear;
            cd.zFar = zFar;
            cd.width = opts.shadowMapRes;
            cd.height = opts.shadowMapRes;
        }
    } else {
        light.cascadeCount = 1u;
        const float zNear = 0.5f;
        const float zFar = 22.0f;
        const float fov = 1.05f; // ~60 degrees
        const Mat4 lightView = Mat4::lookAtRH(light.worldPosition, {0.0f, 0.5f, 0.0f}, {0.0f, 1.0f, 0.0f});
        const Mat4 lightProj = Mat4::perspectiveZO(fov, 1.0f, zNear, zFar);
        auto& cd = light.cascades[0];
        cd.worldToLightClip = Mat4::multiply(lightProj, lightView);
        cd.splitNear = camera.zNear;
        cd.splitFar = camera.zFar;
        const float midDist = 0.5f * (zNear + zFar);
        cd.texelWorldSize = (2.0f * midDist * std::tan(0.5f * fov)) / static_cast<float>(opts.shadowMapRes);
        cd.depthRange = zFar - zNear;
        cd.zNear = zNear;
        cd.zFar = zFar;
        cd.width = opts.shadowMapRes;
        cd.height = opts.shadowMapRes;
    }
    frame.light = light;

    // 2. Render Shadow Maps (exact analytical ray-cast from light frustum) + build pyramids
    frame.shadowMaps.resize(light.cascadeCount);
    frame.pyramids.resize(light.cascadeCount);

    for (uint32_t c = 0u; c < light.cascadeCount; ++c) {
        const auto& cd = light.cascades[c];
        const uint32_t smW = cd.width;
        const uint32_t smH = cd.height;
        auto& sm = frame.shadowMaps[c];
        sm.resize(static_cast<size_t>(smW) * smH, 1.0f);

        if (light.type == LightType::DirectionalCsm) {
            const Vec3 lDir = light.directionToLight;
            const Vec3 sceneCenter{0.0f, 0.6f, 0.0f};
            const Vec3 lightEye = sceneCenter + lDir * 16.0f;
            const Vec3 fwd = normalize(sceneCenter - lightEye); // -lDir
            const Vec3 right = normalize(cross(fwd, {0.0f, 1.0f, 0.0f}));
            const Vec3 up = cross(right, fwd);
            const float halfExt = 0.5f * cd.texelWorldSize * static_cast<float>(smW);

            cynnl::parallelFor(smH, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
                for (uint32_t y = yBegin; y < yEnd; ++y) {
                    const float ndcY = ((static_cast<float>(y) + 0.5f) / static_cast<float>(smH)) * 2.0f - 1.0f;
                    for (uint32_t x = 0u; x < smW; ++x) {
                        const float ndcX = ((static_cast<float>(x) + 0.5f) / static_cast<float>(smW)) * 2.0f - 1.0f;
                        const Vec3 ro = lightEye + right * (ndcX * halfExt) + up * (ndcY * halfExt);
                        const Hit hit = tracePrimary(ro, fwd, cd.zFar);
                        if (hit.hit && hit.t >= cd.zNear) {
                            sm[static_cast<size_t>(y) * smW + x] =
                                std::clamp((hit.t - cd.zNear) / cd.depthRange, 0.0f, 1.0f);
                        } else {
                            sm[static_cast<size_t>(y) * smW + x] = 1.0f;
                        }
                    }
                }
            }, 16u);
        } else {
            const Vec3 fwd = normalize(Vec3{0.0f, 0.5f, 0.0f} - light.worldPosition);
            const Vec3 right = normalize(cross(fwd, {0.0f, 1.0f, 0.0f}));
            const Vec3 up = cross(right, fwd);
            const float tanHalf = std::tan(0.5f * 1.05f);

            cynnl::parallelFor(smH, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
                for (uint32_t y = yBegin; y < yEnd; ++y) {
                    const float ndcY = ((static_cast<float>(y) + 0.5f) / static_cast<float>(smH)) * 2.0f - 1.0f;
                    for (uint32_t x = 0u; x < smW; ++x) {
                        const float ndcX = ((static_cast<float>(x) + 0.5f) / static_cast<float>(smW)) * 2.0f - 1.0f;
                        const Vec3 rd = normalize(fwd + right * (ndcX * tanHalf) + up * (ndcY * tanHalf));
                        const Hit hit = tracePrimary(light.worldPosition, rd, cd.zFar);
                        if (hit.hit) {
                            const float viewDist = dot(hit.pos - light.worldPosition, fwd);
                            if (viewDist >= cd.zNear) {
                                sm[static_cast<size_t>(y) * smW + x] =
                                    std::clamp((viewDist - cd.zNear) / cd.depthRange, 0.0f, 1.0f);
                            }
                        }
                    }
                }
            }, 16u);
        }

        (void)frame.pyramids[c].build(sm, smW, smH);
    }

    // 3. Render Camera G-Buffer + Motion Vectors + 128 SPP Area-Light Ray-Traced GT
    const float aspect = static_cast<float>(opts.width) / static_cast<float>(opts.height);
    const float tanHalfFov = std::tan(0.5f * camera.fovYRad);
    const Vec3 camFwd = normalize(camera.target - camera.position);
    const Vec3 camRight = normalize(cross(camFwd, camera.up));
    const Vec3 camUp = cross(camRight, camFwd);

    Mat4 prevViewProj{};
    const bool hasPrevCam = (opts.prevCamera != nullptr);
    if (hasPrevCam) {
        const Mat4 pv = Mat4::lookAtRH(opts.prevCamera->position, opts.prevCamera->target, opts.prevCamera->up);
        const Mat4 pp = Mat4::perspectiveZO(opts.prevCamera->fovYRad, aspect, opts.prevCamera->zNear, opts.prevCamera->zFar);
        prevViewProj = Mat4::multiply(pp, pv);
    }

    const uint32_t spp = std::max(opts.rayTracedSpp, 1u);

    cynnl::parallelFor(opts.height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const float ndcY = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(opts.height);
            for (uint32_t x = 0u; x < opts.width; ++x) {
                const size_t idx = static_cast<size_t>(y) * opts.width + x;
                const float ndcX = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(opts.width) - 1.0f;
                const Vec3 rd = normalize(camFwd + camRight * (ndcX * aspect * tanHalfFov) + camUp * (ndcY * tanHalfFov));

                const Hit hit = tracePrimary(camera.position, rd, camera.zFar);
                if (!hit.hit) {
                    continue;
                }

                const float linDepth = dot(hit.pos - camera.position, camFwd);
                frame.worldPos[idx] = hit.pos;
                frame.worldNormal[idx] = hit.normal;
                frame.linearDepth[idx] = std::max(linDepth, camera.zNear);
                frame.surfaceTags[idx] = static_cast<uint8_t>(hit.tag);

                // Exact analytical motion vector to previous camera UV
                if (hasPrevCam) {
                    const Vec4 prevClip = prevViewProj.mulPoint(hit.pos);
                    if (prevClip.w > 1e-5f) {
                        const float currU = (static_cast<float>(x) + 0.5f) / static_cast<float>(opts.width);
                        const float currV = (static_cast<float>(y) + 0.5f) / static_cast<float>(opts.height);
                        const float prevU = 0.5f * (prevClip.x / prevClip.w) + 0.5f;
                        const float prevV = 0.5f - 0.5f * (prevClip.y / prevClip.w);
                        frame.motionVectors[idx] = {prevU - currU, prevV - currV};
                    }
                }

                // Region masks for diagnostic metrics
                const Vec3 toLight = computeDirectionToLight(light, hit.pos);
                const float ndotl = dot(hit.normal, toLight);
                if (hit.tag == SurfaceTag::GrazingRamp && ndotl > 0.05f && ndotl < 0.35f) {
                    frame.grazingMask[idx] = 1u;
                }
                if (hit.tag == SurfaceTag::Floor) {
                    // Near contact seams of grounded boxes/sphere
                    const bool nearBox1 = (hit.pos.x >= -1.65f && hit.pos.x <= -0.25f &&
                                           hit.pos.z >= -0.75f && hit.pos.z <= 0.65f);
                    const bool nearBox2 = (hit.pos.x >= -0.65f && hit.pos.x <= 0.55f &&
                                           hit.pos.z >= 0.35f && hit.pos.z <= 1.55f);
                    const float dxS = hit.pos.x - 0.85f;
                    const float dzS = hit.pos.z - 0.70f;
                    const bool nearSphere = (dxS * dxS + dzS * dzS <= 0.80f * 0.80f);
                    if (nearBox1 || nearBox2 || nearSphere) {
                        frame.contactMask[idx] = 1u;
                    }
                }

                // Exact Area-Light Ray-Traced Soft Shadow Ground Truth
                if (opts.computeGroundTruth) {
                    if (ndotl <= 0.0f) {
                        frame.gtVisibility[idx] = 0.0f;
                        continue;
                    }

                    Vec3 lTangent{}, lBitangent{};
                    buildOrthonormalBasis(toLight, lTangent, lBitangent);

                    const uint64_t pixSeed = opts.seed ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ull);
                    cynnl::Rng rng(pixSeed);
                    const float jx = rng.nextUniform01();
                    const float jy = rng.nextUniform01();

                    const Vec3 rayOrigin = hit.pos + hit.normal * 0.002f;
                    const float tanAlpha = std::tan(std::clamp(light.lightAngularRadius, 0.0f, 0.5f));
                    uint32_t unoccluded = 0u;

                    for (uint32_t s = 0u; s < spp; ++s) {
                        const Vec2 disk = r2DiskSample(s, jx, jy);
                        Vec3 sampleDir{};
                        float maxDist = 25.0f;
                        if (light.type == LightType::DirectionalCsm) {
                            sampleDir = normalize(toLight + (lTangent * disk.x + lBitangent * disk.y) * tanAlpha);
                        } else {
                            const Vec3 lightSamplePos = light.worldPosition +
                                (lTangent * disk.x + lBitangent * disk.y) * light.lightWorldRadius;
                            const Vec3 diff = lightSamplePos - rayOrigin;
                            maxDist = std::max(length(diff) - 0.01f, 0.01f);
                            sampleDir = diff / (maxDist + 0.01f);
                        }

                        if (!isOccluded(rayOrigin, sampleDir, maxDist)) {
                            ++unoccluded;
                        }
                    }

                    const float gtV = static_cast<float>(unoccluded) / static_cast<float>(spp);
                    frame.gtVisibility[idx] = gtV;
                    // Refine grazingMask to unoccluded grazing pixels (pure anti-acne test)
                    if (frame.grazingMask[idx] != 0u && gtV < 0.95f) {
                        frame.grazingMask[idx] = 0u;
                    }
                }
            }
        }
    }, 8u);

    return frame;
}

QualityMetrics computeQualityMetrics(std::span<const float> pred,
                                     std::span<const float> gt,
                                     const RenderedFrame& frame) noexcept {
    QualityMetrics m{};
    const size_t nPix = static_cast<size_t>(frame.width) * frame.height;
    if (pred.size() < nPix || gt.size() < nPix) {
        return m;
    }

    double sumAbs = 0.0;
    double sumSq = 0.0;
    double penSumAbs = 0.0;
    double conSumAbs = 0.0;
    double grzSumAbs = 0.0;

    for (size_t i = 0; i < nPix; ++i) {
        if (!(frame.linearDepth[i] > 0.0f)) {
            continue;
        }
        const double p = std::clamp(static_cast<double>(pred[i]), 0.0, 1.0);
        const double g = std::clamp(static_cast<double>(gt[i]), 0.0, 1.0);
        const double err = std::abs(p - g);
        sumAbs += err;
        sumSq += err * err;
        ++m.validPixels;

        if (g > 0.02 && g < 0.98) {
            penSumAbs += err;
            ++m.penumbraPixels;
        }
        if (frame.contactMask[i] != 0u) {
            conSumAbs += err;
            ++m.contactPixels;
        }
        if (frame.grazingMask[i] != 0u) {
            grzSumAbs += err;
            ++m.grazingPixels;
        }
    }

    if (m.validPixels > 0u) {
        m.mae = sumAbs / static_cast<double>(m.validPixels);
        const double mse = sumSq / static_cast<double>(m.validPixels);
        m.rmse = std::sqrt(mse);
        m.psnrDb = (mse > 1e-12) ? (10.0 * std::log10(1.0 / mse)) : 120.0;
    }
    if (m.penumbraPixels > 0u) {
        m.penumbraMae = penSumAbs / static_cast<double>(m.penumbraPixels);
    }
    if (m.contactPixels > 0u) {
        m.contactMae = conSumAbs / static_cast<double>(m.contactPixels);
    }
    if (m.grazingPixels > 0u) {
        m.grazingAcneMae = grzSumAbs / static_cast<double>(m.grazingPixels);
    }
    return m;
}

Status writePpmGrayscale(const std::filesystem::path& path,
                         std::span<const float> visibility,
                         uint32_t width,
                         uint32_t height,
                         std::span<const float> linearDepth) {
    const size_t nPix = static_cast<size_t>(width) * height;
    if (width == 0u || height == 0u || visibility.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "writePpmGrayscale: invalid dimensions or span");
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "writePpmGrayscale: cannot open file");
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgb(nPix * 3u);
    for (size_t i = 0; i < nPix; ++i) {
        if (!linearDepth.empty() && !(linearDepth[i] > 0.0f)) {
            rgb[i * 3u + 0u] = 42u;
            rgb[i * 3u + 1u] = 56u;
            rgb[i * 3u + 2u] = 78u;
            continue;
        }
        const float v = std::clamp(visibility[i], 0.0f, 1.0f);
        // sRGB gamma preview for crisp shadow inspection
        const float g = std::pow(v, 1.0f / 2.2f);
        const uint8_t b = static_cast<uint8_t>(std::round(g * 255.0f));
        rgb[i * 3u + 0u] = b;
        rgb[i * 3u + 1u] = b;
        rgb[i * 3u + 2u] = b;
    }
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return ofs.good() ? Status::success() : Status::error(StatusCode::IoError, "writePpmGrayscale: write error");
}

Status writePpmErrorHeatmap(const std::filesystem::path& path,
                            std::span<const float> pred,
                            std::span<const float> gt,
                            uint32_t width,
                            uint32_t height,
                            float errorGain,
                            std::span<const float> linearDepth) {
    const size_t nPix = static_cast<size_t>(width) * height;
    if (width == 0u || height == 0u || pred.size() < nPix || gt.size() < nPix) {
        return Status::error(StatusCode::InvalidArgument, "writePpmErrorHeatmap: invalid dimensions or span");
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "writePpmErrorHeatmap: cannot open file");
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgb(nPix * 3u);
    for (size_t i = 0; i < nPix; ++i) {
        if (!linearDepth.empty() && !(linearDepth[i] > 0.0f)) {
            rgb[i * 3u + 0u] = 16u;
            rgb[i * 3u + 1u] = 20u;
            rgb[i * 3u + 2u] = 28u;
            continue;
        }
        const float t = std::clamp(std::abs(pred[i] - gt[i]) * errorGain, 0.0f, 1.0f);
        // Inferno-inspired perceptual heatmap: dark indigo -> magenta -> orange -> yellow
        const float r = std::clamp(1.6f * t, 0.0f, 1.0f);
        const float g = std::clamp(1.8f * (t - 0.35f), 0.0f, 1.0f);
        const float b = std::clamp(t < 0.5f ? (0.15f + 1.4f * t) : (1.5f * (1.0f - t)), 0.0f, 1.0f);
        rgb[i * 3u + 0u] = static_cast<uint8_t>(std::round(r * 255.0f));
        rgb[i * 3u + 1u] = static_cast<uint8_t>(std::round(g * 255.0f));
        rgb[i * 3u + 2u] = static_cast<uint8_t>(std::round(b * 255.0f));
    }
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return ofs.good() ? Status::success() : Status::error(StatusCode::IoError, "writePpmErrorHeatmap: write error");
}

} // namespace cynsm
