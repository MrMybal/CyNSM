# CyNSM 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.md) · [MIT](LICENSE)

The [CMake project](CMakeLists.txt) declares source version **0.1.0**. The notes below cover the current source tree.

## Changes since the initial implementation

- Light parameters follow the frame and the pass being recorded. `unitsPerMeter` supports engines that work in centimetres or other units.
- Atlas filtering stays within a cascade tile. Sampling can continue in the next cascade when a point falls outside the current projection.
- Odd-sized shadow maps retain edge blockers in the depth pyramid. Spotlights respect the outer cone.
- The batch path allocates its buffers only when needed. The cooperative-vector path handles networks with 64 or 128 hidden units.

## Integration limits

The host must supply consistent depth, light and surface data. Set the scene scale before extracting features. Temporal stabilization requires suitable motion vectors. GPU acceleration paths depend on the features enabled on the device.

See the [technical reference](docs/TechnicalReference.md) for examples and the [issue tracker](https://github.com/MrMybal/CyNSM/issues) for current reports.
