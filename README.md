# CyNSM — Cy Neural Shadow Map

[Source version 0.1.0](CMakeLists.txt) · [GitHub](https://github.com/MrMybal/CyNSM) · [License](LICENSE)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)
![Vulkan 1.3/1.4](https://img.shields.io/badge/Vulkan-1.3%2F1.4-AC162C.svg)
![Slang](https://img.shields.io/badge/Shaders-Slang-orange.svg)

**CyNSM (Cy Neural Shadow Map)** is a standalone, engine-agnostic, real-time **neural shadow map reconstruction and filtering library** built on **[CyNNL 0.4.0](https://github.com/MrMybal/CyNNL)** in **100% C++20 + Slang + Vulkan 1.3/1.4** (zero Python, zero PyTorch, zero CUDA, strict MIT clean-room license).

In a single compute pass from low-resolution Cascaded Shadow Maps (`256²`–`1024²`, 1–4 cascades) or perspective Spot/Point shadow maps, CyNSM eliminates:
1. **Staircase aliasing** (sub-texel reconstruction),
2. **Shadow acne** on grazing slopes (raw unbiased depth deltas + exact slope cues),
3. **Peter-panning & missing micro contact shadows** (fine-scale contact deltas without destructive binary bias),
4. **Hard edges & noisy PCSS blocker searches** (deterministic multi-scale Shadow Map Pyramid + similar-triangles penumbra features → smooth, noise-free progressive penumbrae).

---

## Architecture

### CMake Targets

| Target | Alias | Dependencies | Purpose |
|---|---|---|---|
| `cynsm_core` | `cynsm::core` | `cynnl::core` (zero Vulkan) | `.cynsm` CRC32 format, CSM/Spot projection, 5-level `CpuShadowPyramid`, 32-float multi-scale feature extractor, BCE+Charbonnier+SpatialGrad loss & exact analytical gradient + finite-diff check, `CpuNsmSession`, analytical Hard SM / PCF16 / PCSS, 3D shadow-trap validation scene + 128 SPP ray-traced GT, `.ppm` dumper |
| `cynsm_vk` | `cynsm::vk` | `cynsm::core`, `cynnl::vk` | Non-owning `VkNsmSession` (`ExternalVkContext`, never owns `VkDevice`), 5-level GPU Shadow Map Pyramid, single-pass `cynnlEvalInline` (`FP16`, `DP4a`, `CoopVec`, `CynnlInlineBuffers` & `CynnlInlineAddresses` BDA), batch `CoopMat` & `recordInferImages`, motion-vector temporal stabilization, analytical PCSS/PCF16/HardSM fallback, `SpirvLibrary` (`CYNSM_EMBED_SPIRV=OFF` supported), public `shaders/public/cynsm.slang` |
| `cynsm_train` | `cynsm::train` | `cynsm::core` (+ `cynsm::vk` if Vulkan ON) | End-to-end CPU & GPU trainer using CyNNL 0.4.0 native Split Forward / Backward (`LossType::External`) |
| `cynsm-train` | — | `cynsm::train` | CLI trainer (`--backend auto\|gpu\|cpu --preset tiny\|balanced\|ultra`) |
| `cynsm-tests-cpu` | — | `cynsm::train`, `doctest` | Headless CPU CI test suite (`-DCYNSM_ENABLE_VULKAN=OFF`) |
| `cynsm-tests-vulkan` | — | `cynsm::train`, `cynsm::vk`, `cynnl::vk_headless` | Cross-vendor GPU parity, Split Forward/Backward training, `512²`/`1024²` quality & temporal stability tests |
| `cynsm-bench` | — | `cynsm::train`, `cynsm::vk`, `cynnl::vk_headless` | 1080p & 1440p GPU timestamp benchmark matrix + `--dump-images <dir>` `.ppm` generator |

### Multi-Scale Shadow Map Feature Vector (`kFeatureDim = 32`, zero padding waste)

All 32 features are deterministic (zero PRNG, zero temporal noise), finite, bounded in `[-1, 1]` / `[0, 1]`, and shared bit-for-bit between `src/core/features.cpp` and `shaders/public/cynsm.slang`:

| Indices | Count | Description |
|---|---:|---|
| `[0..8]` | 9 | Raw unbiased `3×3` L0 signed depth deltas compressed via $\phi(\Delta d, s_{\text{fine}}) = \Delta d / (|\Delta d| + s_{\text{fine}})$ |
| `[9..10]` | 2 | Sub-texel fractional offset $(f_x, f_y) \in [-0.5, 0.5]^2$ |
| `[11..15]` | 5 | Surface $N \cdot L$, slope depth ramp $\phi(\Delta_{\text{texel}}\tan\theta, s_{\text{fine}})$, normalized `lightAngularRadius`, `texelWorldSize`, `linearViewDepth` |
| `[16..27]` | 12 | Shadow Map Pyramid `RGBA32F` (`zMin`, `zMean`, `zMeanSq`, `zMax`) bilinear stats at **L1 (`2×2`)**, **L2 (`4×4`)**, **L3 (`8×8`)**: compressed min/mean deltas, depth std-dev, Chebyshev visibility |
| `[28]` | 1 | Slope-aware local `3×3` blocker ratio |
| `[29]` | 1 | Similar-triangles penumbra width estimate $\log_2(1 + r_{\text{pen}}) / 5$ (assisted by L4 `16×16` min blocker for wide penumbra tails) |
| `[30..31]` | 2 | Deterministic zero-noise inner (`0.45 r`) + outer (`1.0 r`) L0 penumbra coverage & ring gradient |

### `.cynsm` Binary Format (Version 1, Little-Endian, Zero Vulkan)

- **64-byte `CynsmFileHeader`**: magic `"CYNSM\0\r\n"`, `formatVersion = 1`, `preset`, `outputMode`, `featureDim = 32`, `featureVersion = 1`, `totalFileSize`, IEEE 802.3 `payloadCrc32` + `headerCrc32`, section sizes.
- **Payload**: `CynsmMetadata` (64 B) + `FeatureNormalization` (272 B: `mean[32]`, `invStd[32]`, `enabled`) + embedded `.cynnl` payload (`cynnl::serializeNetwork`).
- Atomic file writes (`.tmp` → rename) and strict bounds/CRC32 validation on load.

### Presets & Output Modes

- **`Preset::Tiny`**: `2 × 16` MLP (`LeakyReLU(0.05)` hidden + `Sigmoid` output) — native `CoopVec`, `CoopMat`, `DP4a`, `FP16`.
- **`Preset::Balanced`**: `2 × 32` MLP — native `CoopVec`, `CoopMat`, `DP4a`, `FP16` (recommended).
- **`Preset::Ultra`**: `3 × 48` MLP — native `CoopMat`, `DP4a`, `FP16` (CoopVec inline falls back cleanly via `CYNNL_INLINE_FLAG_COOPVEC_READY`).
- **`OutputMode::DirectVisibility`** (default, `outputDim = 1`): direct soft visibility $V \in [0, 1]$.
- **`OutputMode::HybridFilter`** (`outputDim = 3`): `(directVis, penumbraWeight, contactFactor)` differentiably combined with the adaptive multi-scale visibility.
- **`Backend::AnalyticalPcss` / `Pcf16` / `HardShadowMap`**: built-in Slang & CPU fallbacks sharing the exact same API.

---

## Verified Benchmarks & Quality Results

### 1. Quality vs 128 SPP Ray-Traced Area-Light Ground Truth (Held-out 3D Shadow-Trap Scene)

Autonomous validation scene combining a grazing sloped ramp (`N·L ≈ 0.14–0.24`, shadow acne test), grounded boxes & sphere on `y = 0` (contact shadow / peter-panning test), thin fence posts (`r = 4.2 cm`) & horizontal slatted grille (aliasing test), and tall obelisk / elevated crossbar (progressive penumbra hard → soft):

| Shadow Map Res | Method | PSNR (dB) ↑ | MAE ↓ | Penumbra MAE ↓ | Contact MAE ↓ | Grazing Acne MAE ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`512²` CSM (2 cascades)** | Hard SM (1-tap) | 25.03 | 0.0079 | 0.2490 | 0.0058 | 0.0000 |
| **`512²` CSM (2 cascades)** | PCF 16-taps (Vogel) | 25.38 | 0.0226 | 0.1244 | 0.0191 | 0.0865 |
| **`512²` CSM (2 cascades)** | Analytical PCSS (16+16) | 31.30 | 0.0031 | 0.0834 | 0.0031 | 0.0005 |
| **`512²` CSM (2 cascades)** | **CyNSM `Tiny 2×16` (1200 GPU steps)** | **31.92** | **0.0053** | **0.0673** | **0.0048** | **0.0170** |
| **`512²` CSM (2 cascades)** | **CyNSM `Balanced 2×32` (1200 GPU steps)** | **31.32** | **0.0055** | **0.0668** | **0.0058** | **0.0233** |
| **`1024²` CSM (2 cascades)** | Hard SM (1-tap) | 25.78 | 0.0074 | — | — | — |
| **`1024²` CSM (2 cascades)** | PCF 16-taps (Vogel) | 25.07 | 0.0241 | — | — | — |
| **`1024²` CSM (2 cascades)** | Analytical PCSS (16+16) | 31.05 | 0.0047 | — | — | — |
| **`1024²` CSM (2 cascades)** | **CyNSM `Balanced 2×32` (500 GPU steps)** | **33.30** | **0.0047** | **0.0729** | **0.0039** | **0.0076** |

> At `512²`, **CyNSM Neural cuts Penumbra MAE by ~19% compared to 32-tap Analytical PCSS** (`0.0668` vs `0.0834`) with zero stochastic noise; at `1024²`, it outperforms Analytical PCSS by **+2.25 dB PSNR** (`33.30 dB` vs `31.05 dB`).

### 2. Real-Time GPU Performance (`1080p` & `1440p`, 2-Cascade `512²` CSM)

#### NVIDIA GeForce RTX 3090 (`FP16`, `DP4a`, `CoopMat 16×16×16`, `CoopVec`, `BDA`)

| Method / Preset + Backend | 1080p Eval (ms) | 1080p Total* (ms) | 1440p Eval (ms) | 1440p Total* (ms) |
|---|---:|---:|---:|---:|
| Hard Shadow Map (1-tap) | 0.078 | 0.110 | 0.162 | 0.193 |
| PCF 16-taps (Vogel) | 0.099 | 0.131 | 0.188 | 0.227 |
| Analytical PCSS (16+16) | 0.224 | 0.256 | 0.319 | 0.350 |
| **`Tiny 2×16 [CoopVec]`** | **0.388** | **0.428** | **0.624** | **0.662** |
| **`Tiny 2×16 [CoopVec-BDA]`** | 1.189 | 1.764 | **0.594** | **0.633** |
| **`Balanced 2×32 [CoopVec]`** | 3.557† | 4.309† | **0.814** | **0.845** |
| **`Balanced 2×32 [CoopVec-BDA]`** | **0.554** | **0.586** | **0.955** | **0.994** |
| `Tiny 2×16 [DP4a]` | 3.400 | 3.432 | 4.797 | 4.840 |
| `Tiny 2×16 [CoopMat]` | 3.928 | 3.968 | 6.364 | 6.395 |
| `Tiny 2×16 [FP16]` | 5.153 | 5.191 | 8.001 | 8.032 |
| `Balanced 2×32 [CoopMat]` | 4.153 | 4.184 | 7.627 | 7.666 |
| `Balanced 2×32 [DP4a]` | 4.407 | 4.446 | 7.818 | 7.856 |
| `Balanced 2×32 [FP16]` | 7.508 | 7.539 | 13.165 | 13.204 |
| `Ultra 3×48 [CoopMat]` | 6.414 | 6.454 | 10.290 | 10.329 |
| `Ultra 3×48 [DP4a]` | 7.212 | 7.255 | 12.374 | 12.406 |
| `Ultra 3×48 [FP16]` | 11.137 | 11.175 | 16.963 | 17.001 |

*\*Total includes the 5-level `RGBA32F` Shadow Map Pyramid build (`0.032–0.039 ms` on RTX 3090). †Transient P-state clock transition on one 1080p run; steady P0 clock is `0.55 ms` (1080p) / `0.81 ms` (1440p).*

#### AMD Radeon(TM) Graphics (Integrated 2-CU iGPU: `FP16`, `DP4a`, `CoopMat 16×16×16`, `BDA`)

| Method / Preset + Backend | 1080p Eval (ms) | 1080p Total (ms) | 1440p Eval (ms) | 1440p Total (ms) |
|---|---:|---:|---:|---:|
| Hard Shadow Map (1-tap) | 2.919 | 3.484 | 4.595 | 5.082 |
| PCF 16-taps (Vogel) | 3.481 | 3.959 | 6.039 | 6.513 |
| **Analytical PCSS (16+16 fallback)** | **4.863** | **5.334** | **8.318** | **8.822** |
| `Tiny 2×16 [CoopMat]` | 74.404 | 74.920 | 126.268 | 126.739 |
| `Tiny 2×16 [DP4a]` | 121.453 | 121.936 | 212.590 | 213.125 |
| `Tiny 2×16 [FP16]` | 188.260 | 188.763 | 333.060 | 333.575 |
| `Balanced 2×32 [CoopMat]` | 103.541 | 104.032 | 178.993 | 179.480 |
| `Balanced 2×32 [DP4a]` | 200.458 | 200.947 | 351.855 | 352.337 |
| `Balanced 2×32 [FP16]` | 363.499 | 363.987 | 648.022 | 648.529 |
| `Ultra 3×48 [CoopMat]` | 189.362 | 189.842 | 333.686 | 334.169 |
| `Ultra 3×48 [DP4a]` | 337.981 | 338.466 | 607.734 | 608.277 |
| `Ultra 3×48 [FP16]` | 601.518 | 602.047 | 1057.451 | 1058.256 |

> On ultra-low 2-CU integrated GPUs, CyNSM's built-in **`Backend::AnalyticalPcss`** fallback provides `4.86 ms` 1080p soft shadows behind the exact same C++/Vulkan API, while `CoopMat` accelerates neural evaluation by **2.5×–3.5×** over scalar `FP16`.

### 3. CPU vs GPU Parity & Gradient Verification

- **Analytical Loss Gradient Finite-Diff Check**: `DirectVisibility maxAbsErr = 5.12e-5`, `HybridFilter maxAbsErr = 2.76e-5`.
- **RTX 3090 Parity vs CPU FP32**: `InlineFp16` & `InlineBdaFp16` `MAE = 1.03e-5`, `InlineCoopVec` & `InlineBdaCoopVec` `MAE = 5.20e-5`, `BatchCoopMat` `MAE = 5.20e-5`, `InlineDp4a` `MAE = 3.76e-4`.
- **AMD Radeon Parity vs CPU FP32**: `InlineFp16` & `InlineBdaFp16` `MAE = 1.05e-5`, `BatchCoopMat` `MAE = 8.75e-5`, `InlineDp4a` `MAE = 3.76e-4`.

---

## Build, Test & Usage

### Headless CPU-Only Build (Zero Vulkan)

```bash
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release --output-on-failure
```

### Full Vulkan 1.3/1.4 + Slang Build

```bash
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release --output-on-failure
```

External SPIR-V loading without embedded shader arrays is supported via `-DCYNSM_EMBED_SPIRV=OFF` and `cynsm::vk::SpirvLibrary::loadDirectory()`.

### Training CLI (`cynsm-train`)

```bash
./build/vk-release/cynsm-train \
  --backend auto \
  --preset balanced \
  --views 12 --res 128 --spp 128 --steps 1200 \
  --out cynsm_balanced.cynsm
```

### Benchmarks & Visual `.ppm` Dumps (`cynsm-bench`)

```bash
./build/vk-release/bench/cynsm-bench \
  --device RTX --iters 40 --sm-res 512 \
  --model build/cynsm_tiny.cynsm \
  --dump-images build/dumps --dump-width 512
```

Produces `gt_rt_soft.ppm`, `hard_sm.ppm`, `pcf16.ppm`, `pcss.ppm`, `cynsm_neural.ppm`, and `error_heatmap.ppm`.

### Minimal Vulkan Engine Integration (Non-Owning)

```cpp
#include <cynsm/core/format.hpp>
#include <cynsm/vk/vk_session.hpp>

// 1. Load trained .cynsm weights (zero Vulkan in cynsm::core)
auto model = cynsm::loadCynsmFromFile("cynsm_balanced.cynsm").value();

// 2. Wrap the engine's existing VkDevice via CyNNL's non-owning ExternalVkContext
auto vkCtx = cynnl::vk::VkContext::create(extCtx).value();

cynsm::vk::VkNsmSessionCreateInfo info{};
info.config = model.config;
info.maxWidth = 2560;
info.maxHeight = 1440;
auto session = cynsm::vk::VkNsmSession::create(vkCtx, info).value();

// 3. Record non-blocking upload (once), then for each frame: 5-level pyramid build and 1-pass
//    neural shadow reconstruction
session.recordUploadFromCpu(cmd, model.network, model.normalization, stagingRange);
session.beginFrame(frameIndex % info.maxFramesInFlight);
session.updateLightDesc(lightDesc);
session.recordBuildPyramid(cmd, shadowMapArrayView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           pyramidImage, lightDesc.cascadeCount);
session.recordEvaluate(cmd, evalInputs);
```

### Describing the Light (`LightDesc`, mirrored by `CynsmLightDesc`)

- **Frames and lights**: `recordEvaluate` reads the light given last. A light that does not change is given once; passes already recorded keep theirs, so one session evaluates several lights in a frame (`updateLightDesc(A)`, `recordEvaluate`, `updateLightDesc(B)`, `recordEvaluate`). `beginFrame(slot)` tells the session that the frame last recorded with this slot is over on the GPU.
- **Cascades**: a pixel reads the cascade of its depth, or the next one that covers it when it falls out of that map. In the blend band, a next cascade that does not cover the pixel is ignored. Out of every cascade, a pixel is lit.
- **Spot cone**: a pixel out of the cone of `spotOuterCos` is dark, and costs no network evaluation. `0`, the default, is no cone. The falloff inside the cone is up to the lighting of the host.
- **Atlas**: a cascade may be a tile of a larger shadow map (`uvMin*`, `uvScale*`; `width` and `height` are those of the whole map). No filter reads outside its tile. Align tiles to 16 texels, the footprint of a texel of the coarsest pyramid level. On the GPU, cascade `i` reads layer `i` of the pyramid array: a CSM packed in one map needs that map in every layer.
- **Units**: every distance (light, cascades, G-buffer positions and depths) is in the units of the host, `unitsPerMeter` says how many make a meter (`1` by default, `100` for centimeters). The network works in meters, so the shadows are the same in every unit.

---

## License

MIT License — see [LICENSE](LICENSE). Zero GPL/LGPL or proprietary dependencies.
