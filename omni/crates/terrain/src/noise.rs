//! Deterministic `blake3`-seeded PRNG and pure-algebraic 2D procedural noise.
//!
//! Uses zero `std::f64` trig or transcendental functions so Linux and Windows produce
//! bit-for-bit identical terrain heightfields.

/// Deterministic PRNG seeded via `blake3` (SplitMix64 stepping).
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: u64,
}

impl SeededRng {
    /// Creates a deterministic PRNG from a `u64` seed and domain tag.
    pub fn from_seed(seed: u64, domain: &str) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(domain.as_bytes());
        hasher.update(&seed.to_le_bytes());
        let bytes = hasher.finalize();
        let state = u64::from_le_bytes(bytes.as_bytes()[0..8].try_into().unwrap());
        Self { state }
    }

    /// Generates the next deterministic `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)` using the top 53 bits.
    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a uniform `f64` in `[min, max)`.
    #[inline]
    pub fn next_range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64_unit()
    }
}

/// Pure integer 2D lattice hash mapped deterministically into `[-1.0, 1.0]`.
#[inline]
fn lattice_value(ix: i64, iy: i64, seed: u64) -> f64 {
    let mut h = seed
        ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 27;
    h = h.wrapping_mul(0x3243_F6A8_885A_308D);
    h ^= h >> 31;
    let unit = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    unit * 2.0 - 1.0
}

#[inline]
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Deterministic smooth 2D value noise in `[-1.0, 1.0]`.
pub fn value_noise_2d(x: f64, y: f64, seed: u64) -> f64 {
    let fx = x.floor();
    let fy = y.floor();
    let ix = fx as i64;
    let iy = fy as i64;
    let ux = quintic(x - fx);
    let uy = quintic(y - fy);

    let v00 = lattice_value(ix, iy, seed);
    let v10 = lattice_value(ix + 1, iy, seed);
    let v01 = lattice_value(ix, iy + 1, seed);
    let v11 = lattice_value(ix + 1, iy + 1, seed);

    let nx0 = lerp(v00, v10, ux);
    let nx1 = lerp(v01, v11, ux);
    lerp(nx0, nx1, uy)
}

/// Multi-octave fractional Brownian motion (`fBM`) in approximately `[-1.0, 1.0]`.
pub fn fbm_2d(x: f64, y: f64, seed: u64, octaves: u32, lacunarity: f64, gain: f64) -> f64 {
    let count = octaves.clamp(1, 10);
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    for oct in 0..count {
        let oct_seed = seed.wrapping_add(u64::from(oct).wrapping_mul(0x517C_C1B7_2722_0A95));
        sum += value_noise_2d(x * freq, y * freq, oct_seed) * amp;
        norm += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Ridged multifractal alpine noise in `[0.0, 1.0]` producing sharp mountain ridges.
pub fn ridged_alpine_2d(x: f64, y: f64, seed: u64, octaves: u32) -> f64 {
    let count = octaves.clamp(1, 10);
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut weight = 1.0;

    for oct in 0..count {
        let oct_seed = seed.wrapping_add(u64::from(oct + 17).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let n = value_noise_2d(x * freq, y * freq, oct_seed);
        let mut signal = 1.0 - n.abs();
        signal = signal * signal * weight;
        weight = (signal * 1.8).clamp(0.0, 1.0);
        sum += signal * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }

    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}
