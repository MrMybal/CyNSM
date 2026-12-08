// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cynsm::vk {

// Mirrors CyNNL 0.4.0's SpirvProgramInfo / IShaderBinarySource / SpirvLibrary pattern.
// Supports CYNSM_EMBED_SPIRV=OFF where the host supplies compiled .spv binaries at runtime.
struct SpirvProgramInfo {
    const char* name;
    const char* source;
    const char* entryPoint;
    const char* profile;
    const char* capabilities;
    const char* defines;
};

[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

class IShaderBinarySource {
public:
    virtual ~IShaderBinarySource() = default;
    [[nodiscard]] virtual std::span<const uint32_t> spirv(std::string_view name) const = 0;
};

class SpirvLibrary final : public IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    Status add(std::string_view name, std::span<const uint32_t> words);
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynsm::vk
