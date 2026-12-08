// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"
#include "cynsm/core/cpu_session.hpp"
#include "cynsm/core/pyramid.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynsm {

struct CameraDesc {
    Vec3 position{4.6f, 3.2f, 5.4f};
    Vec3 target{0.0f, 0.7f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    float fovYRad = 0.78539816f; // 45 degrees
    float zNear = 0.1f;
    float zFar = 40.0f;
};

struct SceneRenderOptions {
    uint32_t width = 256u;
    uint32_t height = 192u;
    uint32_t shadowMapRes = 512u;
    uint32_t cascadeCount = 2u;         // 1..4 for DirectionalCsm, 1 for SpotPerspective
    LightType lightType = LightType::DirectionalCsm;
    Vec3 directionToLight{0.48f, 0.74f, 0.47f};
    Vec3 spotPosition{5.0f, 7.0f, 4.5f};
    float lightAngularRadius = 0.042f;  // Area light angular radius in radians
    float lightWorldRadius = 0.35f;     // Area light disk radius for SpotPerspective
    uint32_t rayTracedSpp = 128u;       // Area-light soft shadow GT samples per pixel
    bool computeGroundTruth = true;
    uint64_t seed = 1337ull;
    const CameraDesc* prevCamera = nullptr; // If provided, computes exact analytical motion vectors
};

// Material/region tag per pixel for targeted error diagnostics (acne / contact / penumbra).
enum class SurfaceTag : uint8_t {
    Sky = 0,
    Floor = 1,
    GrazingRamp = 2,      // Shallow N.L ramp (shadow acne torture test)
    GroundedObject = 3,   // Blocks/spheres resting on floor (contact/peter-panning test)
    ThinOccluder = 4,     // Thin fence posts & slatted grille (low-res SM aliasing test)
    TallOccluder = 5      // Tall pillar / floating arch (progressive penumbra test)
};

struct RenderedFrame {
    uint32_t width = 0u;
    uint32_t height = 0u;
    CameraDesc camera{};
    LightDesc light{};

    Vector<Vec3> worldPos;
    Vector<Vec3> worldNormal;
    Vector<float> linearDepth;
    Vector<Vec2> motionVectors;
    Vector<uint8_t> surfaceTags;   // SurfaceTag per pixel
    Vector<uint8_t> contactMask;   // 1 near object-floor contact seams
    Vector<uint8_t> grazingMask;   // 1 on unoccluded grazing slope pixels

    // Raw shadow maps [cascade][smW * smH] and precomputed pyramids.
    std::vector<Vector<float>> shadowMaps;
    std::vector<CpuShadowPyramid> pyramids;

    // Exact area-light ray-traced soft shadow ground truth [W * H] in [0, 1].
    Vector<float> gtVisibility;

    [[nodiscard]] GBufferView gbufferView() const noexcept {
        return {width, height, worldPos, worldNormal, linearDepth, motionVectors};
    }

    [[nodiscard]] TemporalHistoryView historyView(std::span<const float> prevShadow) const noexcept {
        return {prevShadow, linearDepth, worldNormal, prevShadow.size() == size_t(width) * height};
    }
};

// Autonomous analytical 3D shadow-trap validation scene:
//   - Flat floor + grazing tilted ramp (N.L ~ 0.14..0.24, shadow acne test)
//   - Grounded boxes & sphere resting flush on y=0 (contact shadows / zero peter-panning)
//   - Thin fence posts (r=0.035m) + slatted horizontal grille (low-res SM aliasing test)
//   - Tall obelisk + elevated arch & floating crossbar (progressive penumbra hard->soft)
class ShadowTestScene {
public:
    ShadowTestScene();

    // Renders G-Buffer, CSM/Spot shadow maps + pyramids, and 128 SPP ray-traced area-light GT.
    [[nodiscard]] RenderedFrame render(const CameraDesc& camera,
                                       const SceneRenderOptions& opts = {}) const;

    // Traces a shadow ray from `origin` along `dir` up to `maxDist`. Returns true if occluded.
    [[nodiscard]] bool isOccluded(const Vec3& origin, const Vec3& dir, float maxDist) const noexcept;

    // Presets of diverse viewpoints/lights for training & held-out validation.
    [[nodiscard]] static CameraDesc heroCamera() noexcept;
    [[nodiscard]] static CameraDesc orbitCamera(float angleRad, float radius = 7.2f, float height = 3.4f) noexcept;

private:
    struct Box {
        Vec3 bmin;
        Vec3 bmax;
        SurfaceTag tag;
    };
    struct Sphere {
        Vec3 center;
        float radius;
        SurfaceTag tag;
    };
    struct CylinderY {
        Vec3 base;
        float radius;
        float height;
        SurfaceTag tag;
    };
    struct TiltedPlane {
        Vec3 origin;
        Vec3 normal;
        Vec3 tangentU;
        Vec3 tangentV;
        float halfU;
        float halfV;
        SurfaceTag tag;
    };

    struct Hit {
        float t = 1e30f;
        Vec3 pos{};
        Vec3 normal{};
        SurfaceTag tag = SurfaceTag::Sky;
        bool hit = false;
    };

    [[nodiscard]] Hit tracePrimary(const Vec3& ro, const Vec3& rd, float maxT) const noexcept;

    std::vector<Box> boxes_;
    std::vector<Sphere> spheres_;
    std::vector<CylinderY> cylinders_;
    TiltedPlane ramp_{};
};

// Computes PSNR, MAE, RMSE, penumbra MAE, contact MAE, and grazing-acne MAE.
[[nodiscard]] QualityMetrics computeQualityMetrics(std::span<const float> pred,
                                                   std::span<const float> gt,
                                                   const RenderedFrame& frame) noexcept;

// Writes an RGB PPM (P6) image of a [0, 1] scalar shadow visibility buffer.
[[nodiscard]] Status writePpmGrayscale(const std::filesystem::path& path,
                                       std::span<const float> visibility,
                                       uint32_t width,
                                       uint32_t height,
                                       std::span<const float> linearDepth = {});

// Writes an RGB PPM (P6) inferno/turbo-like absolute error heatmap |pred - gt| * gain.
[[nodiscard]] Status writePpmErrorHeatmap(const std::filesystem::path& path,
                                          std::span<const float> pred,
                                          std::span<const float> gt,
                                          uint32_t width,
                                          uint32_t height,
                                          float errorGain = 4.0f,
                                          std::span<const float> linearDepth = {});

} // namespace cynsm
