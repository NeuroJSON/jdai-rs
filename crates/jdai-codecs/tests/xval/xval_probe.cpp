// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The cross-validation probe: writes the golden files that
// crates/jdai-codecs/tests/crossval.rs checks the Rust codecs against.
//
//   g++ -O2 -std=c++11 -I<jdi>/include -o xval_probe xval_probe.cpp <jdi>/build-xval/libjdai.a -pthread
//   ./xval_probe OUTDIR
//
// The case inputs are written next to the streams, so the two sides always
// work on the same bytes. Everything is deterministic: the encoders choose by
// the payload and the level alone, so the goldens can be committed and the
// Rust test runs without a C++ build.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "jdai/codec.hpp"

using jdai::codec::Bytes;

namespace {

void write_file(const std::string& path, const uint8_t* p, size_t n) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }

    if (n != 0 && std::fwrite(p, 1, n, f) != n) {
        std::fprintf(stderr, "short write %s\n", path.c_str());
        std::exit(1);
    }

    std::fclose(f);
}

void write_file(const std::string& path, const Bytes& b) {
    write_file(path, b.data(), b.size());
}

/// The case payloads, deterministic and small: the encoders choose by the
/// payload and the level alone, so no case has to be large to be meaningful.
Bytes case_input(const std::string& name) {
    if (name == "empty") {
        return Bytes();
    }

    if (name == "aaa") {
        return Bytes(1024, static_cast<uint8_t>('a'));
    }

    if (name == "ramp") {
        Bytes b(4096);
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = static_cast<uint8_t>(i % 251);
        }
        return b;
    }

    if (name == "text") {
        const std::string s = "the quick brown fox jumps over the lazy dog. ";
        Bytes b;
        while (b.size() < 2048) {
            b.insert(b.end(), s.begin(), s.end());
        }

        b.resize(2048);
        return b;
    }

    if (name == "rand") {
        // xorshift32, fixed seed: the same bytes on every machine
        Bytes b(4096);
        uint32_t x = 20261211u;
        for (size_t i = 0; i < b.size(); ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            b[i] = static_cast<uint8_t>(x >> 24);
        }

        return b;
    }

    if (name == "zeros") {
        return Bytes(2048, 0);
    }

    if (name == "mod251") {
        Bytes b(2048);
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = static_cast<uint8_t>((i * 7 + 13) % 251);
        }
        return b;
    }

    if (name == "huge") {
        Bytes b(65536);
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = static_cast<uint8_t>((i / 7) % 13 * 4 + (i % 251));
        }
        return b;
    }

    std::fprintf(stderr, "unknown case %s\n", name.c_str());
    std::exit(1);
}

const char* const kCases[] = {"empty", "aaa", "ramp", "text", "rand", "zeros", "mod251", "huge"};
const char* const kB64Cases[] = {"empty", "one", "two", "three", "text", "rand"};

Bytes b64_input(const std::string& name) {
    if (name == "one") {
        return Bytes{0x78};
    }

    if (name == "two") {
        return Bytes{0x01, 0x02};
    }

    if (name == "three") {
        return Bytes{0x01, 0x02, 0x03};
    }

    return case_input(name); // empty, text, rand
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s OUTDIR\n", argv[0]);
        return 1;
    }

    const std::string dir = argv[1];

    // the case inputs and the raw deflate streams at every level
    for (const char* name : kCases) {
        const Bytes data = case_input(name);
        write_file(dir + "/" + name + ".in", data);

        for (int level = 0; level <= 9; ++level) {
            Bytes out;
            jdai::codec::deflate_raw(data.data(), data.size(), level, true, out, 3);
            write_file(dir + "/" + name + ".L" + std::to_string(level) + ".cpp", out);
        }

        // the zlib and gzip streams with the default options (level 6)
        write_file(dir + "/" + name + ".zlib.cpp", jdai::codec::zlib_compress(data.data(), data.size()));
        write_file(dir + "/" + name + ".gzip.cpp", jdai::codec::gzip_compress(data.data(), data.size()));

        // the zstd frames at every level
        for (int level = 1; level <= 19; ++level) {
            write_file(dir + "/" + name + ".zL" + std::to_string(level) + ".cpp",
                       jdai::codec::zstd_compress(data.data(), data.size(), level));
        }

        // the lz4 blocks at the levels the Rust test checks; the empty input
        // is skipped for the HC levels, where the bundled LZ4HC segfaults
        // (the zmat toolbox refuses the empty input for every method as well)
        for (int level : {0, 8, 9, 10, 11, 12}) {
            if (data.empty() && level > 0) {
                continue;
            }

            write_file(dir + "/" + name + ".lzL" + std::to_string(level) + ".cpp",
                       jdai::codec::lz4_compress(data.data(), data.size(), level));
        }
    }

    // the base64 goldens in the three line modes
    for (const char* name : kB64Cases) {
        const Bytes data = b64_input(name);
        write_file(dir + "/" + name + ".bin", data);

        for (int mode = 1; mode <= 3; ++mode) {
            write_file(dir + "/b64." + name + ".m" + std::to_string(mode) + ".cpp",
                       jdai::codec::base64_encode(data.data(), data.size(), mode));
        }
    }

    // the byte shuffle goldens: the input is exactly count * es bytes, as
    // shuffle_bytes on both sides requires
    for (size_t es : {size_t(1), size_t(2), size_t(4), size_t(8)}) {
        for (size_t count : {size_t(0), size_t(1), size_t(999), size_t(70000)}) {
            const std::string tag = "shuf_e" + std::to_string(es) + "_c" + std::to_string(count);
            Bytes data(count * es);
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] = static_cast<uint8_t>(i % 251);
            }
            write_file(dir + "/" + tag + ".in", data);

            Bytes shuf(data.size());
            jdai::codec::shuffle_bytes(data.data(), shuf.data(), count, es);
            write_file(dir + "/" + tag + ".shuf.cpp", shuf);
        }
    }

    std::printf("wrote the cross-validation goldens to %s\n", dir.c_str());
    return 0;
}