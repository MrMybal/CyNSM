// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cynsm {

// Reuse CyNNL status/result/allocator types directly (zero duplication).
using StatusCode = cynnl::StatusCode;
using Status = cynnl::Status;
template <typename T>
using Result = cynnl::Result<T>;
template <typename T>
using Vector = cynnl::Vector<T>;

inline constexpr uint32_t kFeatureDim = 32u;
inline constexpr uint32_t kMaxCascades = 4u;
inline constexpr uint32_t kPyramidLevels = 5u; // L0 (1x1), L1 (2x2), L2 (4x4), L3 (8x8), L4 (16x16)
inline constexpr uint32_t kFeatureVersion = 1u;

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------
enum class Preset : uint32_t {
    Tiny = 0,     // 2 x 16 MLP (ultra-fast, CoopVec native)
    Balanced = 1, // 2 x 32 MLP (recommended quality/perf, CoopVec native)
    Ultra = 2,    // 3 x 48 MLP (maximum penumbra & contact fidelity)
    Custom = 3
};

[[nodiscard]] constexpr const char* presetName(Preset p) noexcept {
    switch (p) {
    case Preset::Tiny:     return "tiny";
    case Preset::Balanced: return "balanced";
    case Preset::Ultra:    return "ultra";
    case Preset::Custom:   return "custom";
    }
    return "unknown";
}

enum class Backend : uint32_t {
    Neural = 0,         // CyNSM neural reconstruction (CyNNL 0.4.0)
    AnalyticalPcss = 1, // Built-in 16+16 tap analytical PCSS fallback
    Pcf16 = 2,          // Built-in 16-tap Vogel-disk PCF
    HardShadowMap = 3   // Raw 1-tap shadow map (baseline comparison)
};

[[nodiscard]] constexpr const char* backendName(Backend b) noexcept {
    switch (b) {
    case Backend::Neural:         return "neural";
    case Backend::AnalyticalPcss: return "pcss";
    case Backend::Pcf16:          return "pcf16";
    case Backend::HardShadowMap:  return "hard_sm";
    }
    return "unknown";
}

enum class OutputMode : uint32_t {
    // Network outputs 1 float: final soft visibility V in [0, 1] (Sigmoid).
    DirectVisibility = 0,
    // Network outputs 3 floats (Sigmoid): (directVis, penumbraBlend, contactOcclusion)
    // differentiably combined with the multi-scale adaptive penumbra visibility.
    HybridFilter = 1
};

enum class LightType : uint32_t {
    DirectionalCsm = 0, // Orthographic 1..4 cascade shadow maps
    SpotPerspective = 1 // Perspective shadow map (spot or point-light cube face)
};

// ---------------------------------------------------------------------------
// Lightweight deterministic 3D math (row-major Mat4, matches cynsm.slang)
// ---------------------------------------------------------------------------
struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3 operator+(const Vec3& r) const noexcept { return {x + r.x, y + r.y, z + r.z}; }
    constexpr Vec3 operator-(const Vec3& r) const noexcept { return {x - r.x, y - r.y, z - r.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
};

constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return {v.x * s, v.y * s, v.z * s}; }

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

[[nodiscard]] inline float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

[[nodiscard]] inline float lengthSq(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(lengthSq(v)); }

[[nodiscard]] inline Vec3 normalize(const Vec3& v) noexcept {
    const float len = length(v);
    return (len > 1e-8f) ? (v / len) : Vec3{0.0f, 1.0f, 0.0f};
}

// Row-major 4x4 matrix: row r is m[r*4 + 0..3].
// Multiplying column vector v = (x, y, z, w)^T gives out[r] = dot(row_r, v).
struct Mat4 {
    float m[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    [[nodiscard]] Vec4 mul(const Vec4& v) const noexcept {
        return {
            m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3] * v.w,
            m[4] * v.x + m[5] * v.y + m[6] * v.z + m[7] * v.w,
            m[8] * v.x + m[9] * v.y + m[10] * v.z + m[11] * v.w,
            m[12] * v.x + m[13] * v.y + m[14] * v.z + m[15] * v.w
        };
    }

    [[nodiscard]] Vec4 mulPoint(const Vec3& p) const noexcept {
        return mul({p.x, p.y, p.z, 1.0f});
    }

    [[nodiscard]] static Mat4 multiply(const Mat4& a, const Mat4& b) noexcept {
        Mat4 r{};
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += a.m[row * 4 + k] * b.m[k * 4 + col];
                }
                r.m[row * 4 + col] = sum;
            }
        }
        return r;
    }

    // Right-handed look-at view matrix: +X right, +Y up, -Z forward (camera looks toward `target`).
    [[nodiscard]] static Mat4 lookAtRH(const Vec3& eye, const Vec3& target, const Vec3& upHint) noexcept {
        const Vec3 f = normalize(target - eye);
        Vec3 up = upHint;
        if (std::abs(dot(f, normalize(up))) > 0.995f) {
            up = (std::abs(f.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
        }
        const Vec3 r = normalize(cross(f, up));
        const Vec3 u = cross(r, f);

        Mat4 v{};
        v.m[0] = r.x;  v.m[1] = r.y;  v.m[2] = r.z;  v.m[3] = -dot(r, eye);
        v.m[4] = u.x;  v.m[5] = u.y;  v.m[6] = u.z;  v.m[7] = -dot(u, eye);
        v.m[8] = -f.x; v.m[9] = -f.y; v.m[10] = -f.z; v.m[11] = dot(f, eye);
        v.m[12] = 0.0f; v.m[13] = 0.0f; v.m[14] = 0.0f; v.m[15] = 1.0f;
        return v;
    }

    // Orthographic projection mapping [l,r]x[b,t] -> [-1,1]^2, view z in [-zFar, -zNear] -> [0, 1].
    [[nodiscard]] static Mat4 orthoZO(float left, float right, float bottom, float top,
                                      float zNear, float zFar) noexcept {
        Mat4 p{};
        for (float& x : p.m) x = 0.0f;
        p.m[0] = 2.0f / (right - left);
        p.m[3] = -(right + left) / (right - left);
        p.m[5] = 2.0f / (top - bottom);
        p.m[7] = -(top + bottom) / (top - bottom);
        p.m[10] = -1.0f / (zFar - zNear);
        p.m[11] = -zNear / (zFar - zNear);
        p.m[15] = 1.0f;
        return p;
    }

    // Perspective projection (Vulkan depth [0, 1], right-handed -Z forward).
    [[nodiscard]] static Mat4 perspectiveZO(float fovYRad, float aspect, float zNear, float zFar) noexcept {
        const float f = 1.0f / std::tan(0.5f * fovYRad);
        Mat4 p{};
        for (float& x : p.m) x = 0.0f;
        p.m[0] = f / aspect;
        p.m[5] = f;
        p.m[10] = zFar / (zNear - zFar);
        p.m[11] = (zNear * zFar) / (zNear - zFar);
        p.m[14] = -1.0f;
        return p;
    }
};
static_assert(sizeof(Mat4) == 64, "Mat4 must be 64 bytes");

// ---------------------------------------------------------------------------
// Quality evaluation metrics
// ---------------------------------------------------------------------------
struct QualityMetrics {
    double mae = 0.0;
    double rmse = 0.0;
    double psnrDb = 0.0;
    double penumbraMae = 0.0;     // MAE restricted to penumbra pixels (0.02 < gt < 0.98)
    double contactMae = 0.0;      // MAE restricted to contact shadow mask
    double grazingAcneMae = 0.0;  // MAE restricted to unoccluded grazing slope mask
    uint32_t validPixels = 0;
    uint32_t penumbraPixels = 0;
    uint32_t contactPixels = 0;
    uint32_t grazingPixels = 0;
};

} // namespace cynsm
