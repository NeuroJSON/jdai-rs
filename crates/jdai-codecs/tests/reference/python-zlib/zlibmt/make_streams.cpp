// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Proprietary and confidential; see LICENSE in the repository root.
// Writes zlibmt streams (full-flush blocks joined into one zlib stream) for check_streams.py.
// Build against libmimagen.a; run with an output folder.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "mima_deflate.hpp"
int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::mt19937_64 g(7);
    const std::size_t n = (std::size_t(3) << 20) + 12345;
    std::vector<std::vector<std::uint8_t>> inputs(3, std::vector<std::uint8_t>(n));
    for (std::size_t i = 0; i < n; ++i) {
        inputs[0][i] = static_cast<std::uint8_t>(g());                       // random
        inputs[1][i] = static_cast<std::uint8_t>(std::sin(i * 1e-3) * 100);  // smooth
        inputs[2][i] = static_cast<std::uint8_t>(i % 5 ? 0 : g() % 4);        // runs
    }
    for (std::size_t k = 0; k < inputs.size(); ++k) {
        for (int lv : {0, 1, 6, 9}) {
            mima::codec::ParallelOptions o;
            o.level = lv;
            o.blocksize = mima::codec::zlibmt_block_bytes(n);
            const auto z = mima::codec::zlib_compress(inputs[k].data(), n, o);
            const std::string base = dir + "/in" + std::to_string(k) + "_lv" + std::to_string(lv);
            FILE* f = std::fopen((base + ".z").c_str(), "wb");
            std::fwrite(z.data(), 1, z.size(), f);
            std::fclose(f);
            f = std::fopen((base + ".raw").c_str(), "wb");
            std::fwrite(inputs[k].data(), 1, n, f);
            std::fclose(f);
        }
    }
}
