// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The random numbers the benchmark payloads are built from, ported from
//! libstdc++ so the Rust cases hold the very same bytes as the C++ `bench_jdai`
//! ones: `std::mt19937_64` (the 64-bit Mersenne Twister), `std::normal_distribution`,
//! `std::uniform_int_distribution` and `std::uniform_real_distribution`, with
//! libstdc++'s exact algorithms (the Marsaglia polar method, `generate_canonical`,
//! and the downscaling rejection).
//!
//! The tests below check the first outputs against a dump of the C++ side
//! (`bench/dump_rng.cpp`), so a change here that drifts from libstdc++ fails.

/// The 64-bit Mersenne Twister (`std::mt19937_64`): w=64, n=312, m=156, r=31.
pub struct Mt19937_64 {
    mt: [u64; 312],
    idx: usize,
}

const N: usize = 312;
const M: usize = 156;
const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
/// The top `w - r` = 33 bits of a state word, `(~0) << r` for r = 31.
const UPPER_MASK: u64 = 0xFFFF_FFFF_8000_0000;
/// The low `r` = 31 bits of a state word, the complement of the upper mask.
const LOWER_MASK: u64 = 0x0000_0000_7FFF_FFFF;
/// The seeding multiplier (`f`).
const F: u64 = 6_364_136_223_846_793_005;

impl Mt19937_64 {
    /// Seeds with one value, as `std::mt19937_64 rng(seed)` does: the state is
    /// filled by the seeding linear congruential generator.
    pub fn new(seed: u64) -> Mt19937_64 {
        let mut mt = [0u64; N];
        mt[0] = seed;

        for i in 1..N {
            mt[i] = F
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> (64 - 2)))
                .wrapping_add(i as u64);
        }

        Mt19937_64 { mt, idx: N }
    }

    /// The next state block (the twist), refilling `mt` in place, as
    /// libstdc++'s `_M_gen_rand` does: the first `n - m` words read the old
    /// state, the rest read the words the first loop has already rewritten.
    fn twist(&mut self) {
        for k in 0..(N - M) {
            let y = (self.mt[k] & UPPER_MASK) | (self.mt[k + 1] & LOWER_MASK);
            self.mt[k] = self.mt[k + M] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
        }

        for k in (N - M)..(N - 1) {
            let y = (self.mt[k] & UPPER_MASK) | (self.mt[k + 1] & LOWER_MASK);
            // k + M - N, left to right: k >= N - M, so k + M is in range and
            // the subtraction does not underflow (as C++'s k + (m - n) wraps)
            self.mt[k] = self.mt[k + M - N] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
        }

        let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
        self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
        self.idx = 0;
    }

    /// The next 64-bit output, tempered.
    pub fn next_u64(&mut self) -> u64 {
        if self.idx >= N {
            self.twist();
        }

        let mut x = self.mt[self.idx];
        self.idx += 1;

        // tempering, as libstdc++'s mersenne_twister_engine does it:
        // (>>29 & 0x5555555555555555), (<<17 & 0x71D67FFFEDA60000),
        // (<<37 & 0xFFF7EEE000000000), (>>43)
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^= x >> 43;
        x
    }

    /// The next output as a double in `[0, 1)`, as libstdc++'s
    /// `generate_canonical<double, 53>` does for this engine: the 64-bit output
    /// converted to a double (rounded, as C's `(double)uint64` is) and divided
    /// by 2^64 in double arithmetic, clamped below 1.
    pub fn next_f64(&mut self) -> f64 {
        // 2^64 as a double, exactly (a power of two in range)
        let two_pow_64 = (1u64 << 62) as f64 * 4.0;
        let v = self.next_u64() as f64 / two_pow_64;

        if v >= 1.0 {
            f64::from_bits(v.to_bits() - 1)
        } else {
            v
        }
    }
}

/// `std::normal_distribution<double>` (mean 0, stddev 1): libstdc++'s Marsaglia
/// polar method, which draws two uniforms at a time and keeps the second.
pub struct Normal {
    rng: Mt19937_64,
    saved: f64,
    saved_available: bool,
}

impl Normal {
    /// A standard normal over this engine.
    pub fn new(rng: Mt19937_64) -> Normal {
        Normal {
            rng,
            saved: 0.0,
            saved_available: false,
        }
    }

    /// The engine, after the draws taken so far.
    pub fn into_rng(self) -> Mt19937_64 {
        self.rng
    }

    /// The next standard normal draw.
    pub fn next(&mut self) -> f64 {
        let ret;

        if self.saved_available {
            self.saved_available = false;
            ret = self.saved;
        } else {
            let (x, y, r2);

            loop {
                let x1 = 2.0 * self.rng.next_f64() - 1.0;
                let y1 = 2.0 * self.rng.next_f64() - 1.0;
                let r = x1 * x1 + y1 * y1;

                if r <= 1.0 && r != 0.0 {
                    x = x1;
                    y = y1;
                    r2 = r;
                    break;
                }
            }

            let mult = (-2.0 * r2.ln() / r2).sqrt();
            self.saved = x * mult;
            self.saved_available = true;
            ret = y * mult;
        }

        // mean 0, stddev 1
        ret
    }
}

/// `std::uniform_int_distribution<i32>` over `[0, b]`: libstdc++'s downscaling
/// rejection (the engine's range is far wider than the result's).
pub struct UniformInt {
    rng: Mt19937_64,
    /// `b - a`
    urange: u64,
    /// `a`
    a: i32,
    /// `urngrange / (urange + 1)`
    scaling: u64,
    /// `(urange + 1) * scaling`
    past: u64,
}

impl UniformInt {
    /// A uniform integer over `[a, b]` (here `[0, 999999]`, as `int_big` uses).
    pub fn new(rng: Mt19937_64, a: i32, b: i32) -> UniformInt {
        // the engine range is 2^64 - 1 (min 0, max 2^64 - 1); the result is
        // i32, so the unsigned common type is u64 and this is the downscaling
        // branch
        let urngrange = u64::MAX; // (2^64 - 1) - 0
        let urange = (b as u64).wrapping_sub(a as u64);
        let uerange = urange + 1;
        let scaling = urngrange / uerange;
        let past = uerange * scaling;

        UniformInt {
            rng,
            urange,
            a,
            scaling,
            past,
        }
    }

    /// The engine, after the draws taken so far.
    pub fn into_rng(self) -> Mt19937_64 {
        self.rng
    }

    /// The next draw.
    pub fn next(&mut self) -> i32 {
        let urngrange = u64::MAX;
        let mut ret;

        if urngrange > self.urange {
            // downscaling: reject until the draw is below `past`, then scale
            loop {
                ret = self.rng.next_u64();

                if ret < self.past {
                    break;
                }
            }

            ret /= self.scaling;
        } else {
            ret = self.rng.next_u64();
        }

        (ret as i32).wrapping_add(self.a)
    }
}

/// `std::uniform_real_distribution<double>` over `[0, 1)`: one
/// `generate_canonical` draw per call (the distribution holds no state).
pub struct UniformReal {
    rng: Mt19937_64,
}

impl UniformReal {
    /// A uniform real over `[0, 1)` over this engine.
    pub fn new(rng: Mt19937_64) -> UniformReal {
        UniformReal { rng }
    }

    /// The next draw in `[0, 1)`.
    pub fn next(&mut self) -> f64 {
        self.rng.next_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The first outputs of std::mt19937_64(1) and (2), from bench/dump_rng.cpp.
    #[test]
    fn the_engine_matches_libstdcxx() {
        let mut r = Mt19937_64::new(1);
        let first = [
            2469588189546311528,
            2516265689700432462,
            8323445853463659930,
            387828560950575246,
            6472927700900931384,
            16811588669333006409,
            8683844110200328628,
            1372899666868390665,
        ];

        for &want in &first {
            assert_eq!(r.next_u64(), want);
        }

        let mut r2 = Mt19937_64::new(2);
        let second = [
            16668552215174154828,
            15684088468973760345,
            14458935525009338917,
            17069087732856008243,
        ];

        for &want in &second {
            assert_eq!(r2.next_u64(), want);
        }
    }

    // The first standard normals of std::normal_distribution over mt19937_64(1).
    // The literals are the exact C++ outputs, to the last digit.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn the_normal_matches_libstdcxx() {
        let mut n = Normal::new(Mt19937_64::new(1));
        let want = [
            -0.38683176162103994,
            -0.039399956754155308,
            0.68682363917932543,
            -0.24894784633514505,
            -0.79514624370949216,
            -0.05464685232137164,
        ];

        for &w in &want {
            let got = n.next();
            assert!((got - w).abs() < 1e-15, "got {got}, want {w}");
        }
    }

    // The first int32 draws after the rand_big normals are burned, as int_big
    // takes them from the same engine.
    #[test]
    fn the_uniform_int_matches_libstdcxx() {
        let mut n = Normal::new(Mt19937_64::new(1));

        for _ in 0..2048 * 2048 {
            n.next();
        }

        let mut u = UniformInt::new(n.into_rng(), 0, 999999);
        let want = [321762, 219894, 283044, 840293];

        for &w in &want {
            assert_eq!(u.next(), w);
        }
    }

    // The first uniform reals after the rand_big normals and the int_big ints
    // are burned, as the small case takes them. The literals are the exact C++
    // outputs, to the last digit.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn the_uniform_real_matches_libstdcxx() {
        let mut n = Normal::new(Mt19937_64::new(1));

        for _ in 0..2048 * 2048 {
            n.next();
        }

        let mut u = UniformInt::new(n.into_rng(), 0, 999999);

        for _ in 0..2048 * 2048 {
            u.next();
        }

        let mut r = UniformReal::new(u.into_rng());
        let want = [
            0.39364269918677702,
            0.44876808209406743,
            0.2926214019488515,
            0.55047461795123975,
            0.017692547648793151,
            0.12341633051705138,
        ];

        for &w in &want {
            let got = r.next();
            assert!((got - w).abs() < 1e-15, "got {got}, want {w}");
        }
    }
}
