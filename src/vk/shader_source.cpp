// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/vk/shader_source.hpp"
#include "cynnl/vk/shader_source.hpp"

#if CYNSM_EMBEDDED_SPIRV
#include "cynsm_builtin_spirv.hpp"
#endif

#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace cynsm::vk {

namespace {

inline constexpr SpirvProgramInfo kPrograms[] = {
#define CYNSM_PROGRAM(name, src, entry, prof, caps, defs) \
    {#name, src, entry, prof, caps, defs},
#include "programs.inc"
#undef CYNSM_PROGRAM
};

} // namespace

std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return kPrograms;
}

const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    for (const auto& p : kPrograms) {
        if (name == p.name) {
            return &p;
        }
    }
    return nullptr;
}

bool hasEmbeddedSpirv() noexcept {
#if CYNSM_EMBEDDED_SPIRV
    return true;
#else
    return false;
#endif
}

std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept {
#if CYNSM_EMBEDDED_SPIRV
    for (const auto& e : detail::kBuiltinSpirv) {
        if (name == e.name) {
            return e.words;
        }
    }
#else
    (void)name;
#endif
    return {};
}

struct SpirvLibrary::Impl {
    std::map<std::string, std::vector<uint32_t>, std::less<>> modules;
};

SpirvLibrary::SpirvLibrary() : impl_(std::make_unique<Impl>()) {}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary&&) noexcept = default;
SpirvLibrary& SpirvLibrary::operator=(SpirvLibrary&&) noexcept = default;

Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    if (!findSpirvProgram(name)) {
        return Status::error(StatusCode::InvalidArgument, "SpirvLibrary::add: unknown program name");
    }
    if (auto st = cynnl::vk::validateSpirv(words, name); !st.ok()) {
        return st;
    }
    impl_->modules[std::string(name)] = std::vector<uint32_t>(words.begin(), words.end());
    return Status::success();
}

Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.empty() || (bytes.size() % 4u) != 0u) {
        return Status::error(StatusCode::InvalidFormat, "SpirvLibrary::addBytes: size must be non-zero multiple of 4");
    }
    std::vector<uint32_t> words(bytes.size() / 4u);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return add(name, words);
}

Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    uint32_t loaded = 0u;
    std::map<std::string, std::vector<uint32_t>, std::less<>> staged;

    for (const auto& info : kPrograms) {
        const auto filePath = directory / (std::string(info.name) + ".spv");
        std::error_code ec;
        if (!std::filesystem::exists(filePath, ec)) {
            if (requireAll) {
                return Status::error(StatusCode::IoError,
                                     std::string("SpirvLibrary::loadDirectory: missing ") + filePath.string());
            }
            continue;
        }
        std::ifstream ifs(filePath, std::ios::binary | std::ios::ate);
        if (!ifs) {
            return Status::error(StatusCode::IoError,
                                 std::string("SpirvLibrary::loadDirectory: cannot open ") + filePath.string());
        }
        const auto size = static_cast<size_t>(ifs.tellg());
        if (size == 0u || (size % 4u) != 0u) {
            return Status::error(StatusCode::InvalidFormat,
                                 std::string("SpirvLibrary::loadDirectory: invalid .spv size for ") + info.name);
        }
        ifs.seekg(0);
        std::vector<uint32_t> words(size / 4u);
        ifs.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(size));
        if (!ifs.good()) {
            return Status::error(StatusCode::IoError,
                                 std::string("SpirvLibrary::loadDirectory: read failed for ") + info.name);
        }
        if (auto st = cynnl::vk::validateSpirv(words, info.name); !st.ok()) {
            return st;
        }
        staged[info.name] = std::move(words);
        ++loaded;
    }

    for (auto& [k, v] : staged) {
        impl_->modules[k] = std::move(v);
    }
    return loaded;
}

std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    const auto it = impl_->modules.find(name);
    if (it == impl_->modules.end()) {
        return {};
    }
    return it->second;
}

uint32_t SpirvLibrary::size() const noexcept {
    return static_cast<uint32_t>(impl_->modules.size());
}

void SpirvLibrary::clear() noexcept {
    impl_->modules.clear();
}

} // namespace cynsm::vk
