<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Technical reference</a><br>
      <a href="https://github.com/MrMybal/CyNSM">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Shadow Map</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source build</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSM</h1>

**CyNSM** reconstructs soft shadows from the depth maps and surface data that a renderer already produces. It supports cascaded directional shadows and spotlights, with a CPU reference implementation and a Vulkan path.

> **0.1.0** · Train a model offline or start with one of the built-in analytical filters. See the [version notes and limitations](VERSION.md) and the [issue tracker](https://github.com/MrMybal/CyNSM/issues).

| Unfiltered shadow map | Neural reconstruction of the same view |
|:---:|:---:|
| [![Unfiltered shadow map](assets/screenshots/hard_sm.png)](assets/screenshots/hard_sm.png) | [![Neural reconstruction of the same view](assets/screenshots/cynsm_neural.png)](assets/screenshots/cynsm_neural.png) |

## How a shadow is reconstructed

A five-level pyramid summarizes nearby shadow-map depths. Each pixel contributes 32 features, including depth differences, surface orientation and an estimate of penumbra width. The network predicts visibility or blends its prediction with a spatial filter.

- **Direct visibility.** Use `OutputMode::DirectVisibility` for a single value from fully shadowed to fully lit.
- **Hybrid filtering.** Use `OutputMode::HybridFilter` to combine a prediction with the local penumbra and contact information.
- **Comparison.** Switch to a hard shadow map, PCF16 or PCSS on the same inputs. The Vulkan session can use motion vectors for temporal stabilization.

---

## Installation

Build from source with a C++20 compiler, CMake 3.23 or newer and Ninja. On Windows, use an x64 Visual Studio developer shell. The CPU path runs without a GPU, Vulkan or Slang.

Use [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) in a sibling directory. The library also accepts CyNNL 0.4.0 as its minimum version.

## Source, build and required libraries

### Build and test on CPU

Start in an empty directory. If you already have CyNNL, skip its clone and point `CYNNL_DIR` to the existing checkout.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSM.git
cd CyNSM
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSM_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Train a first shadow model

```sh
./build/cpu/cynsm-train --backend cpu --preset tiny --steps 4 --views 2 --res 32 --spp 4 --out build/cpu/shadow.cynsm
```

The trainer creates two small views, runs four steps and saves `build/cpu/shadow.cynsm`. This checks the training and save path. Increase the number of views, samples and steps for a usable filter.

### Integrate with your renderer

Link `cynsm::core` for CPU evaluation, `cynsm::train` to fit models or `cynsm::vk` for GPU evaluation. Set `LightDesc::unitsPerMeter` to `100` if positions and depths use centimetres. The default is `1` for metres.

<details>
<summary><strong>Build the optional Vulkan backend</strong></summary>

Use a Vulkan 1.3 or newer device and driver with the features required by your chosen backend. Put `slangc` on `PATH` or set `CYNNL_SLANGC_PATH` to the executable. The commands below disable automatic compiler downloads.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSM_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

By default the library embeds SPIR-V. Set `-DCYNSM_EMBED_SPIRV=OFF` to load shader binaries at runtime.

</details>

---

## License

CyNSM is distributed under the [MIT License](LICENSE). Keep the copyright and permission notices when redistributing the code.

### Libraries and tools

| Component · source | License · terms | Use and scope |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Neural network runtime on CPU and, optionally, Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OR MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Vulkan declarations for GPU builds. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Loads Vulkan entry points in GPU builds. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Test suites only. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compiles GPU shaders to SPIR-V at build time. |

## References and links

- [Technical reference, examples and measurements](docs/TechnicalReference.md)
- [Shadow features](include/cynsm/core/features.hpp)
- [Trainer API](include/cynsm/train/trainer.hpp)
- [Vulkan session](include/cynsm/vk/vk_session.hpp)
- [Public Slang module](shaders/public/cynsm.slang)
- [CyNNL dependency notices](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNSM)
- [Issues](https://github.com/MrMybal/CyNSM/issues)
