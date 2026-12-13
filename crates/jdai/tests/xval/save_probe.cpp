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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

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

/// The number battery: the awkward doubles and floats — whole numbers and
/// those past 2^53, the exponent thresholds of the %.Pg layout, the classic
/// rounding cases, the extremes and the non-finite ones — in arrays of their
/// element type, and the integer scalars of every width.
jdai::Value numbers() {
    const double ds[] = {
        0.0,
        -0.0,
        1.0,
        -1.5,
        7.0,
        0.1,
        1e-4,
        1e-5,
        1.23456789012345e-7,
        1e15,
        1e16,
        1e30,
        -1e30,
        9007199254740991.0,
        9007199254740992.0,
        1234567890123456789.0,
        0.30000000000000004,
        5e-324,
        1.7976931348623157e308,
        -4.67441e-123,
        1.0 / 3.0,
        2.0 / 3.0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };

    jdai::NDArray d = jdai::NDArray::make(jdai::DType::Double, {sizeof(ds) / sizeof(ds[0])});
    double* pd = d.mutable_data<double>();

    for (size_t k = 0; k < d.numel(); ++k) {
        pd[k] = ds[k];
    }

    const float fs[] = {
        1.5f,
        0.1f,
        1e-5f,
        1e-7f,
        3.4028235e38f,
        1.1754944e-38f,
        1.4012985e-45f,
        -0.0f,
        16777216.0f,
        0.3f,
        1.0f / 3.0f,
    };

    jdai::NDArray s = jdai::NDArray::make(jdai::DType::Single, {sizeof(fs) / sizeof(fs[0])});
    float* ps = s.mutable_data<float>();

    for (size_t k = 0; k < s.numel(); ++k) {
        ps[k] = fs[k];
    }

    jdai::Value v = jdai::Value::object();
    v["i8"] = static_cast<signed char>(-128);
    v["i16"] = static_cast<short>(-32768);
    v["i32"] = static_cast<int>(-2147483648LL);
    v["i64"] = static_cast<long long>(-9223372036854775807LL - 1);
    v["u8"] = static_cast<unsigned char>(255);
    v["u16"] = static_cast<unsigned short>(65535);
    v["u32"] = static_cast<unsigned int>(4294967295U);
    v["u64"] = static_cast<unsigned long long>(18446744073709551615ULL);
    v["d"] = d;
    v["s"] = s;
    return v;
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

/// {"m\xff": [1,2,3], "a": 1}: a member whose name is not UTF-8. The table
/// locates it with the name bytes in the path ("$.m\xff"), as C++'s
/// std::string path does; the document keeps those bytes too.
jdai::Value nonutf8() {
    jdai::Value v = jdai::Value::object();
    std::vector<jdai::Value> arr;
    arr.push_back(jdai::Value(1));
    arr.push_back(jdai::Value(2));
    arr.push_back(jdai::Value(3));
    v[std::string("m") + char('\xff')] = jdai::Value(arr);
    v["a"] = jdai::Value(1);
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

    // the number battery: JSON text (NaN and Inf as the nonfinite mode says)
    // and BJData (their bits), and JSON with the literal non-finite forms
    {
        const jdai::Value n = numbers();

        jdai::SaveOptions o;
        o.format = jdai::Format::JSON;
        write_file(dir + "/numbers_json", jdai::save_bytes(n, o));

        jdai::SaveOptions b;
        b.format = jdai::Format::BJData;
        write_file(dir + "/numbers_bj", jdai::save_bytes(n, b));

        jdai::SaveOptions lit;
        lit.format = jdai::Format::JSON;
        lit.json.nonfinite = jdai::JsonWriteOptions::NonFiniteLiteral;
        write_file(dir + "/numbers_json_literal", jdai::save_bytes(n, lit));
    }

    {
        jdai::SaveOptions o;
        o.format = jdai::Format::BJData;
        write_file(dir + "/bjdata_plain", jdai::save_bytes(v, o));
    }

    // a member whose name is not UTF-8: the table locates it with the name
    // bytes in the path, and the document keeps them
    {
        const jdai::Value u = nonutf8();

        jdai::SaveOptions o;
        o.format = jdai::Format::JSON;
        o.mmap = jdai::SaveOptions::MmapOn;
        write_file(dir + "/mmap_nonutf8_json", jdai::save_bytes(u, o));

        jdai::SaveOptions b;
        b.format = jdai::Format::BJData;
        b.mmap = jdai::SaveOptions::MmapOn;
        write_file(dir + "/mmap_nonutf8_bjdata", jdai::save_bytes(u, b));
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

    // the update goldens: the exact bytes after each step of the update
    // sequence of C++ test_mmap.cpp's update_in_place, in both file formats —
    // a value that fits stays where it was, one that does not moves after the
    // document behind a _DataReplace_ stub, and a member the table does not
    // list (or a place too small for the stub) rewrites the file
    for (int j = 0; j < 2; ++j) {
        const bool json = j == 1;
        const std::string suffix = json ? "_json" : "_bj";
        const std::string path = dir + (json ? "/u.jmat" : "/u.pmat");
        jdai::save(path, v);

        jdai::update(path, "name", jdai::Value(std::string("ok")));
        write_file(dir + "/upd_fits" + suffix, read_file(path));

        jdai::update(path, "name", jdai::Value(std::string(300, 'x')));
        write_file(dir + "/upd_moved" + suffix, read_file(path));

        jdai::update(path, "name", jdai::Value(std::string("short")));
        write_file(dir + "/upd_moved_again" + suffix, read_file(path));

        jdai::update(path, "added", jdai::Value::integer(5));
        write_file(dir + "/upd_added" + suffix, read_file(path));

        jdai::update(path, "count", jdai::Value(std::string(100, 'y')));
        write_file(dir + "/upd_too_small" + suffix, read_file(path));

        std::remove(path.c_str());
    }

    // the tile goldens: the chunked_arrays flow of C++ test_more.cpp (minus
    // its repack and moved_fraction parts), over a 32x32x16 single volume in
    // 16x16x8 zlib tiles with an index and slack; the Rust test replays the
    // steps over the same file bytes
    {
        jdai::NDArray a = jdai::NDArray::make(jdai::DType::Single, {32, 32, 16});
        float* pa = a.mutable_data<float>();
        const size_t half = a.numel() / 2;

        for (size_t k = 0; k < half; ++k) {
            pa[k] = static_cast<float>(std::sin(0.01 * static_cast<double>(k)));
        }

        jdai::Value doc = jdai::Value::object();
        doc["vol"] = a;
        doc["note"] = std::string("tiles");
        jdai::SaveOptions so;
        so.jdata.compression = "zlib";
        so.jdata.compress_min = 0;
        so.jdata.chunks = {16, 16, 8};
        so.jdata.chunk_index = true;
        so.binary.chunk_slack = 4;
        const std::string path = dir + "/t.pmat";
        jdai::save(path, doc, so);
        write_file(dir + "/tiles_bj", read_file(path));

        jdai::ChunkedArray ca;

        if (!ca.open(path, "vol")) {
            std::fprintf(stderr, "the tiles did not open\n");
            return 1;
        }

        std::vector<std::uint64_t> blo, bhi;
        ca.tile_box({3, 20, 9}, {5, 21, 10}, blo, bhi);
        jdai::Value box = ca.read(blo, bhi);
        jdai::NDArray nb = box.nd().to_order(jdai::Order::RowMajor);
        nb.buf = jdai::allocate_bytes(nb.nbytes());

        for (size_t k = 0; k < nb.numel(); ++k) {
            nb.mutable_data<float>()[k] = 2.5f;
        }

        jdai::EncodeOptions eo;
        ca.layout(eo);
        jdai::EncodeOptions ec = eo;
        ec.chunk_constants = true;
        std::size_t written = 0;

        if (!ca.write_tiles(blo, nb, ec, &written)) {
            std::fprintf(stderr, "the constant tile did not write\n");
            return 1;
        }

        write_file(dir + "/tiles_const_bj", read_file(path));

        // noise does not fit the slot of a tile of zeros: the chunk moves
        // after the document as a replacement record
        jdai::ChunkedArray third;

        if (!third.open(path, "vol")) {
            std::fprintf(stderr, "the tiles did not reopen\n");
            return 1;
        }

        jdai::NDArray noise = nb;
        noise.buf = jdai::allocate_bytes(nb.nbytes());
        std::uint32_t s = 12345;

        for (size_t k = 0; k < noise.numel(); ++k) {
            s = s * 1664525u + 1013904223u;
            noise.mutable_data<float>()[k] = static_cast<float>(s) * 1e-9f;
        }

        const std::vector<std::uint64_t> b2lo = {16, 0, 0};

        if (!third.write_tiles(b2lo, noise, eo, &written)) {
            std::fprintf(stderr, "the noise tile did not write\n");
            return 1;
        }

        write_file(dir + "/tiles_noise_bj", read_file(path));

        // rewritten in its record, which has room to grow
        jdai::ChunkedArray moved;

        if (!moved.open(path, "vol")) {
            std::fprintf(stderr, "the tiles did not reopen again\n");
            return 1;
        }

        noise.mutable_data<float>()[0] = 1.0f;

        if (!moved.write_tiles(b2lo, noise, eo, &written)) {
            std::fprintf(stderr, "the record rewrite did not write\n");
            return 1;
        }

        write_file(dir + "/tiles_record_bj", read_file(path));
        std::remove(path.c_str());
    }

    // the repack goldens: C++ test_more.cpp's moved_values flow — members that
    // outgrow their place move after the document, and the repack compacts
    // them back; the Rust test replays the steps and compares the bytes
    for (int j = 0; j < 2; ++j) {
        const bool json = j == 1;
        const std::string suffix = json ? "_json" : "_bj";
        const std::string path = dir + (json ? "/m.jmat" : "/m.pmat");
        jdai::Value doc = jdai::Value::object();
        doc["a"] = std::string(40, 'a');
        doc["q\"uote"] = std::string(40, 'b'); // a name that JSON escapes
        doc["b"] = jdai::Value::array({std::string(40, 'c'), std::string("x")});
        doc["n"] = 3;
        jdai::SaveOptions so;
        so.format = json ? jdai::Format::JSON : jdai::Format::BJData;
        jdai::save(path, doc, so);

        jdai::Value big = jdai::Value::object();
        big["x"] = std::string(500, 'x');
        big["list"] = jdai::Value::array({std::string("l0"), std::string("l1"), std::string("l2")});
        jdai::update(path, "a", big);
        jdai::update(path, "q\"uote", std::string(300, 'q'));
        jdai::Value deep = jdai::Value::object();
        deep["deep"] = std::string(200, 'd');
        jdai::update(path, "b", jdai::Value::array({deep, std::string("seven")}));
        jdai::update(path, "n", 4);
        jdai::repack(path);
        write_file(dir + "/repacked" + suffix, read_file(path));
        std::remove(path.c_str());
    }

    return 0;
}