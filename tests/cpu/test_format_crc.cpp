// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynsm/core/cpu_session.hpp"
#include "cynsm/core/format.hpp"
#include "cynnl/core/executor.hpp"
#include "cynnl/core/host_allocator.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <vector>

TEST_CASE(".cynsm binary format roundtrip and CRC32 corruption rejection") {
    cynsm::NsmConfig cfg{};
    cfg.preset = cynsm::Preset::Balanced;
    cfg.outputMode = cynsm::OutputMode::DirectVisibility;
    cfg.seed = 12345ull;

    auto sessRes = cynsm::CpuNsmSession::create(cfg);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();
    sess.metadata().trainingSteps = 420u;
    sess.metadata().trainPsnrDb = 31.5f;
    sess.metadata().trainMae = 0.014f;
    sess.normalization().enabled = 1u;
    sess.normalization().mean[0] = 0.25f;
    sess.normalization().invStd[0] = 2.0f;

    auto bytesRes = cynsm::serializeCynsm(sess.config(), sess.metadata(), sess.normalization(), sess.network());
    REQUIRE(bytesRes.ok());
    const auto& bytes = bytesRes.value();
    REQUIRE(bytes.size() > sizeof(cynsm::CynsmFileHeader));

    // Roundtrip deserialization
    auto loadRes = cynsm::deserializeCynsm(bytes);
    REQUIRE(loadRes.ok());
    const auto& loaded = loadRes.value();
    CHECK(loaded.config.preset == cynsm::Preset::Balanced);
    CHECK(loaded.config.hiddenWidth == 32u);
    CHECK(loaded.config.hiddenLayers == 2u);
    CHECK(loaded.metadata.trainingSteps == 420u);
    CHECK(loaded.metadata.trainPsnrDb == doctest::Approx(31.5f));
    CHECK(loaded.normalization.enabled == 1u);
    CHECK(loaded.normalization.mean[0] == doctest::Approx(0.25f));
    CHECK(loaded.normalization.invStd[0] == doctest::Approx(2.0f));

    // Bit-identical inference after roundtrip
    std::vector<float> testIn(64u * cynsm::kFeatureDim, 0.0f);
    cynnl::Rng rng(99ull);
    for (float& x : testIn) x = rng.nextUniform(-1.0f, 1.0f);
    std::vector<float> outA(64u), outB(64u);
    REQUIRE(sess.network().tryInfer(testIn, outA, 64u).ok());
    REQUIRE(loaded.network.tryInfer(testIn, outB, 64u).ok());
    for (size_t i = 0; i < outA.size(); ++i) {
        CHECK(outA[i] == doctest::Approx(outB[i]).epsilon(1e-6f));
    }

    // Corrupt header byte -> must fail ChecksumMismatch
    {
        auto bad = bytes;
        bad[16] ^= 0xFFu;
        auto r = cynsm::deserializeCynsm(bad);
        CHECK(!r.ok());
        CHECK(r.status().code == cynsm::StatusCode::ChecksumMismatch);
    }

    // Corrupt payload byte -> must fail ChecksumMismatch
    {
        auto bad = bytes;
        bad[sizeof(cynsm::CynsmFileHeader) + 8u] ^= 0x01u;
        auto r = cynsm::deserializeCynsm(bad);
        CHECK(!r.ok());
        CHECK(r.status().code == cynsm::StatusCode::ChecksumMismatch);
    }

    // Truncated buffer -> must fail InvalidFormat
    {
        auto r = cynsm::deserializeCynsm(std::span<const uint8_t>(bytes.data(), 32u));
        CHECK(!r.ok());
        CHECK(r.status().code == cynsm::StatusCode::InvalidFormat);
    }

    // File save & load atomic roundtrip
    const auto tmpFile = std::filesystem::temp_directory_path() / "cynsm_unit_test_roundtrip.cynsm";
    REQUIRE(sess.save(tmpFile).ok());
    auto loadedSessRes = cynsm::CpuNsmSession::load(tmpFile);
    REQUIRE(loadedSessRes.ok());
    CHECK(loadedSessRes.value().metadata().trainingSteps == 420u);
    std::error_code ec;
    std::filesystem::remove(tmpFile, ec);
}

TEST_CASE("CyNNL host allocator and parallel executor integration") {
    struct CountingHeap {
        std::atomic<uint64_t> allocs{0};
        static void* alloc(void* ud, size_t bytes, size_t align) {
            auto* self = static_cast<CountingHeap*>(ud);
            self->allocs.fetch_add(1u, std::memory_order_relaxed);
            align = std::max(align, alignof(void*));
#if defined(_MSC_VER)
            return _aligned_malloc(bytes, align);
#else
            void* p = nullptr;
            if (posix_memalign(&p, align, bytes) != 0) return nullptr;
            return p;
#endif
        }
        static void freeFn(void*, void* mem, size_t, size_t) {
#if defined(_MSC_VER)
            _aligned_free(mem);
#else
            std::free(mem);
#endif
        }
    };

    CountingHeap heap{};
    cynnl::HostAllocatorCallbacks cb{&heap, &CountingHeap::alloc, &CountingHeap::freeFn};
    cynnl::setHostAllocator(&cb);

    {
        cynsm::CpuShadowPyramid pyr;
        std::vector<float> sm(64u * 64u, 0.5f);
        REQUIRE(pyr.build(sm, 64u, 64u).ok());
        CHECK(heap.allocs.load() > 0u);
    }

    cynnl::setHostAllocator(nullptr);
}
