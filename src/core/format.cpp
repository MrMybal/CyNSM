// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include "cynsm/core/format.hpp"
#include "cynnl/core/serializer.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>

namespace cynsm {

namespace {

static_assert(std::endian::native == std::endian::little,
              "CyNSM .cynsm binary format requires a little-endian host");

inline constexpr char kCynsmMagic[8] = {'C', 'Y', 'N', 'S', 'M', '\0', '\r', '\n'};
inline constexpr size_t kHeaderCrcOffset = offsetof(CynsmFileHeader, headerCrc32);
static_assert(kHeaderCrcOffset == 44u, "headerCrc32 must start at byte 44");

bool validateNormalization(const FeatureNormalization& norm) noexcept {
    if (norm.enabled > 1u) {
        return false;
    }
    for (uint32_t i = 0u; i < kFeatureDim; ++i) {
        if (!std::isfinite(norm.mean[i]) || !std::isfinite(norm.invStd[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

Result<std::vector<uint8_t>> serializeCynsm(const NsmConfig& config,
                                            const CynsmMetadata& metadata,
                                            const FeatureNormalization& normalization,
                                            const cynnl::CpuNetwork& network,
                                            cynnl::SaveFlags cynnlFlags) {
    if (auto st = validateConfig(config); !st.ok()) {
        return st;
    }
    if (!validateNormalization(normalization)) {
        return Status::error(StatusCode::InvalidArgument, "serializeCynsm: non-finite FeatureNormalization");
    }

    auto cynnlBytesRes = cynnl::serializeNetwork(network, cynnlFlags);
    if (!cynnlBytesRes.ok()) {
        return cynnlBytesRes.status();
    }
    const auto& cynnlBytes = cynnlBytesRes.value();

    const uint64_t payloadSize = sizeof(CynsmMetadata) + sizeof(FeatureNormalization) + cynnlBytes.size();
    const uint64_t totalSize = sizeof(CynsmFileHeader) + payloadSize;
    if (totalSize > kCynsmMaxFileSize) {
        return Status::error(StatusCode::OutOfRange, "serializeCynsm: file exceeds kCynsmMaxFileSize");
    }

    std::vector<uint8_t> out(static_cast<size_t>(totalSize), 0u);

    CynsmMetadata meta = metadata;
    meta.version = kCynsmFormatVersion;
    meta.preset = static_cast<uint32_t>(config.preset);
    meta.outputMode = static_cast<uint32_t>(config.outputMode);
    meta.temporalHistoryWeight = config.temporal.historyWeight;
    meta.temporalDepthRejectRel = config.temporal.depthRejectRel;
    meta.temporalNormalRejectDot = config.temporal.normalRejectDot;

    size_t cursor = sizeof(CynsmFileHeader);
    std::memcpy(out.data() + cursor, &meta, sizeof(CynsmMetadata));
    cursor += sizeof(CynsmMetadata);
    std::memcpy(out.data() + cursor, &normalization, sizeof(FeatureNormalization));
    cursor += sizeof(FeatureNormalization);
    std::memcpy(out.data() + cursor, cynnlBytes.data(), cynnlBytes.size());

    CynsmFileHeader hdr{};
    std::memcpy(hdr.magic, kCynsmMagic, sizeof(kCynsmMagic));
    hdr.formatVersion = kCynsmFormatVersion;
    hdr.flags = 0u;
    hdr.preset = static_cast<uint32_t>(config.preset);
    hdr.outputMode = static_cast<uint32_t>(config.outputMode);
    hdr.featureDim = kFeatureDim;
    hdr.featureVersion = kFeatureVersion;
    hdr.totalFileSize = totalSize;
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out.data() + sizeof(CynsmFileHeader),
                                                             static_cast<size_t>(payloadSize)));
    hdr.headerCrc32 = 0u;
    hdr.metaSize = static_cast<uint32_t>(sizeof(CynsmMetadata));
    hdr.normSize = static_cast<uint32_t>(sizeof(FeatureNormalization));
    hdr.cynnlByteSize = static_cast<uint64_t>(cynnlBytes.size());

    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr),
                                                            kHeaderCrcOffset));
    std::memcpy(out.data(), &hdr, sizeof(CynsmFileHeader));
    return out;
}

Result<std::vector<uint8_t>> serializeCynsm(const CynsmModel& model, cynnl::SaveFlags cynnlFlags) {
    return serializeCynsm(model.config, model.metadata, model.normalization, model.network, cynnlFlags);
}

Result<CynsmModel> deserializeCynsm(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynsmFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: buffer smaller than 64-byte header");
    }
    if (bytes.size() > kCynsmMaxFileSize) {
        return Status::error(StatusCode::OutOfRange, "deserializeCynsm: buffer exceeds kCynsmMaxFileSize");
    }

    CynsmFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CynsmFileHeader));

    if (std::memcmp(hdr.magic, kCynsmMagic, sizeof(kCynsmMagic)) != 0) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: invalid magic");
    }
    if (hdr.formatVersion != kCynsmFormatVersion) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: unsupported formatVersion");
    }
    if (hdr.flags != 0u) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: unknown header flags");
    }
    const uint32_t expectedHdrCrc = cynnl::crc32(bytes.subspan(0u, kHeaderCrcOffset));
    if (expectedHdrCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "deserializeCynsm: header CRC32 mismatch");
    }
    if (hdr.featureDim != kFeatureDim || hdr.featureVersion != kFeatureVersion) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: incompatible featureDim/featureVersion");
    }
    if (hdr.metaSize != sizeof(CynsmMetadata) || hdr.normSize != sizeof(FeatureNormalization)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: unexpected metadata/norm section size");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: totalFileSize mismatch");
    }
    const uint64_t expectedTotal = sizeof(CynsmFileHeader) + static_cast<uint64_t>(hdr.metaSize) +
                                   static_cast<uint64_t>(hdr.normSize) + hdr.cynnlByteSize;
    if (expectedTotal != hdr.totalFileSize) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: section sizes do not match totalFileSize");
    }

    const auto payloadSpan = bytes.subspan(sizeof(CynsmFileHeader));
    const uint32_t expectedPayloadCrc = cynnl::crc32(payloadSpan);
    if (expectedPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "deserializeCynsm: payload CRC32 mismatch");
    }

    CynsmMetadata meta{};
    FeatureNormalization norm{};
    size_t cursor = sizeof(CynsmFileHeader);
    std::memcpy(&meta, bytes.data() + cursor, sizeof(CynsmMetadata));
    cursor += sizeof(CynsmMetadata);
    std::memcpy(&norm, bytes.data() + cursor, sizeof(FeatureNormalization));
    cursor += sizeof(FeatureNormalization);

    if (!validateNormalization(norm)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: invalid FeatureNormalization");
    }

    auto netRes = cynnl::deserializeNetwork(bytes.subspan(cursor, static_cast<size_t>(hdr.cynnlByteSize)));
    if (!netRes.ok()) {
        return netRes.status();
    }

    const auto& netCfg = netRes.value().config();
    if (netRes.value().inputDim() != kFeatureDim) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: embedded network inputDim != 32");
    }
    const uint32_t expectedOutDim = (hdr.outputMode == static_cast<uint32_t>(OutputMode::HybridFilter)) ? 3u : 1u;
    if (netRes.value().outputDim() != expectedOutDim) {
        return Status::error(StatusCode::InvalidFormat, "deserializeCynsm: embedded network outputDim mismatch");
    }

    NsmConfig cfg{};
    cfg.preset = static_cast<Preset>(hdr.preset);
    cfg.outputMode = static_cast<OutputMode>(hdr.outputMode);
    cfg.backend = Backend::Neural;
    cfg.hiddenWidth = netCfg.mlp.hiddenWidth;
    cfg.hiddenLayers = netCfg.mlp.hiddenLayers;
    cfg.learningRate = netCfg.optimizer.learningRate;
    cfg.weightDecay = netCfg.optimizer.weightDecay;
    cfg.enableEma = netCfg.ema.enabled;
    cfg.emaDecay = netCfg.ema.decay;
    cfg.enableQat = netCfg.qat.enabled;
    cfg.seed = netCfg.seed;
    cfg.temporal.historyWeight = meta.temporalHistoryWeight;
    cfg.temporal.depthRejectRel = meta.temporalDepthRejectRel;
    cfg.temporal.normalRejectDot = meta.temporalNormalRejectDot;

    if (auto st = validateConfig(cfg); !st.ok()) {
        return st;
    }

    CynsmModel model{};
    model.config = cfg;
    model.metadata = meta;
    model.normalization = norm;
    model.network = std::move(netRes.value());
    return model;
}

Status saveCynsmToFile(const NsmConfig& config,
                       const CynsmMetadata& metadata,
                       const FeatureNormalization& normalization,
                       const cynnl::CpuNetwork& network,
                       const std::filesystem::path& path,
                       cynnl::SaveFlags cynnlFlags) {
    auto bytesRes = serializeCynsm(config, metadata, normalization, network, cynnlFlags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    const auto& bytes = bytesRes.value();

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::filesystem::path tmpPath = path;
    tmpPath += ".tmp";

    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::error(StatusCode::IoError, "saveCynsmToFile: failed to open temp file");
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmpPath, ec);
            return Status::error(StatusCode::IoError, "saveCynsmToFile: write failed");
        }
    }

    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmpPath, path, ec);
        if (ec) {
            std::filesystem::remove(tmpPath, ec);
            return Status::error(StatusCode::IoError, "saveCynsmToFile: atomic rename failed");
        }
    }
    return Status::success();
}

Status saveCynsmToFile(const CynsmModel& model,
                       const std::filesystem::path& path,
                       cynnl::SaveFlags cynnlFlags) {
    return saveCynsmToFile(model.config, model.metadata, model.normalization, model.network, path, cynnlFlags);
}

Result<CynsmModel> loadCynsmFromFile(const std::filesystem::path& path) {
    std::error_code ec;
    const auto fileSize = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "loadCynsmFromFile: file not found or unreadable");
    }
    if (fileSize > kCynsmMaxFileSize) {
        return Status::error(StatusCode::OutOfRange, "loadCynsmFromFile: file exceeds size limit");
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "loadCynsmFromFile: failed to open file");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(fileSize));
    if (fileSize > 0u) {
        ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fileSize));
        if (!ifs.good()) {
            return Status::error(StatusCode::IoError, "loadCynsmFromFile: read error");
        }
    }
    return deserializeCynsm(bytes);
}

} // namespace cynsm
