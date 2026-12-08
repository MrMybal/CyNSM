// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsm/core/config.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynsm {

inline constexpr uint32_t kCynsmFormatVersion = 1u;
inline constexpr uint64_t kCynsmMaxFileSize = 512ull << 20; // 512 MiB safety cap

// 64-byte little-endian file header for .cynsm binary weights container.
struct CynsmFileHeader {
    char magic[8];            // "CYNSM\0\r\n"
    uint32_t formatVersion;   // 1
    uint32_t flags;           // 0 (reserved)
    uint32_t preset;          // Preset enum
    uint32_t outputMode;      // OutputMode enum
    uint32_t featureDim;      // 32
    uint32_t featureVersion;  // 1
    uint64_t totalFileSize;   // Total byte size of .cynsm stream
    uint32_t payloadCrc32;    // IEEE 802.3 CRC32 over bytes [64 .. totalFileSize)
    uint32_t headerCrc32;     // IEEE 802.3 CRC32 over bytes [0 .. 44)
    uint32_t metaSize;        // sizeof(CynsmMetadata)
    uint32_t normSize;        // sizeof(FeatureNormalization)
    uint64_t cynnlByteSize;   // Size of embedded .cynnl serialized network
};
static_assert(sizeof(CynsmFileHeader) == 64, "CynsmFileHeader must be exactly 64 bytes");

// Fixed-size POD metadata stored in .cynsm (64 bytes).
struct CynsmMetadata {
    uint32_t version = kCynsmFormatVersion;
    uint32_t preset = static_cast<uint32_t>(Preset::Balanced);
    uint32_t outputMode = static_cast<uint32_t>(OutputMode::DirectVisibility);
    uint32_t trainingSteps = 0u;
    float trainPsnrDb = 0.0f;
    float trainMae = 0.0f;
    float temporalHistoryWeight = 0.85f;
    float temporalDepthRejectRel = 0.03f;
    float temporalNormalRejectDot = 0.90f;
    float reserved[7] = {};
};
static_assert(sizeof(CynsmMetadata) == 64, "CynsmMetadata must be exactly 64 bytes");

struct CynsmModel {
    NsmConfig config{};
    CynsmMetadata metadata{};
    FeatureNormalization normalization{};
    cynnl::CpuNetwork network;
};

[[nodiscard]] Result<std::vector<uint8_t>> serializeCynsm(
    const NsmConfig& config,
    const CynsmMetadata& metadata,
    const FeatureNormalization& normalization,
    const cynnl::CpuNetwork& network,
    cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<std::vector<uint8_t>> serializeCynsm(
    const CynsmModel& model,
    cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<CynsmModel> deserializeCynsm(std::span<const uint8_t> bytes);

[[nodiscard]] Status saveCynsmToFile(
    const NsmConfig& config,
    const CynsmMetadata& metadata,
    const FeatureNormalization& normalization,
    const cynnl::CpuNetwork& network,
    const std::filesystem::path& path,
    cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Status saveCynsmToFile(
    const CynsmModel& model,
    const std::filesystem::path& path,
    cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<CynsmModel> loadCynsmFromFile(const std::filesystem::path& path);

} // namespace cynsm
