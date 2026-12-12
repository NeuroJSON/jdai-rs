// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The save cross-validation probe: writes the golden files that
// crates/jdai/tests/save_xval.rs checks the Rust save path against.
//
//   g++ -O2 -std=c++11 -I<jdi>/include -o save_probe save_probe.cpp <jdi>/build-xval/libjdai.a -pthread
//   ./save_probe OUTDIR
//
// The document is deterministic and the writers choose by the value alone,
// so the goldens can be committed and the Rust test runs without a C++
// build. Each golden is the exact bytes a save writes: the table (when one
// is written) and the document together.

#include <cstdio>
#include <cstdlib>
#include <string>

#include "jdai/jdai.hpp"

namespace {

void write_file(const std::string& path, const std::string& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");

    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }

    if (!bytes.empty() && std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) {
        std::fprintf(stderr, "short write %s\n", path.c_str());
        std::exit(1);
    }

    std::fclose(f);
}

std::string read_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");

    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(1);
    }

    std::string s;
    char buf[65536];
    size_t n;

    while ((n = std::fread(buf, 1, sizeof(buf), f)) != 0) {
        s.append(buf, n);
    }

    std::fclose(f);
    return s;
}

/// The sample document: a plain member, one with a dot in its name (the one
/// member "a.b", not a path), a number, and an array whose JSON form is an
/// annotated object with a payload worth a locator of its own.
jdai::Value sample() {
    jdai::Value v = jdai::Value::object();
    v["name"] = std::string("scan");
    v["a.b"] = std::string("dotted");
    v["count"] = static_cast<long long>(7);

    jdai::NDArray a = jdai::NDArray::make(jdai::DType::Double, {1000});
    double* p = a.mutable_data<double>();

    for (size_t k = 0; k < a.numel(); ++k) {
        p[k] = static_cast<double>(k % 251);
    }

    v["img"] = a;
    return v;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: save_probe OUTDIR\n");
        return 1;
    }

    const std::string dir = argv[1];
    const jdai::Value v = sample();

    // save_bytes with a table on request: JSON and BJData
    {
        jdai::SaveOptions o;
        o.format = jdai::Format::JSON;
        o.mmap = jdai::SaveOptions::MmapOn;
        write_file(dir + "/json_on", jdai::save_bytes(v, o));
    }

    {
        jdai::SaveOptions o;
        o.format = jdai::Format::BJData;
        o.mmap = jdai::SaveOptions::MmapOn;
        write_file(dir + "/bjdata_on", jdai::save_bytes(v, o));
    }

    // save_bytes without a table
    {
        jdai::SaveOptions o;
        o.format = jdai::Format::JSON;
        write_file(dir + "/json_plain", jdai::save_bytes(v, o));
    }

    {
        jdai::SaveOptions o;
        o.format = jdai::Format::BJData;
        write_file(dir + "/bjdata_plain", jdai::save_bytes(v, o));
    }

    // save to a file: the default writes the table for the mmap extensions
    // (.pmat BJData, .jmat JSON) and not for a plain name
    const std::string pmat = dir + "/x.pmat";
    jdai::save(pmat, v);
    write_file(dir + "/file_pmat", read_file(pmat));
    std::remove(pmat.c_str());

    const std::string jmat = dir + "/x.jmat";
    jdai::save(jmat, v);
    write_file(dir + "/file_jmat", read_file(jmat));
    std::remove(jmat.c_str());

    const std::string plain = dir + "/x.json";
    jdai::save(plain, v);
    write_file(dir + "/file_plain", read_file(plain));
    std::remove(plain.c_str());

    return 0;
}