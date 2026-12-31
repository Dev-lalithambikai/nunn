//! Matrix products with the widest vectors the processor has (decision 340), chosen while
//! the program runs. Every width gives the bits of the plain sums: each result is
//! 0 + a0·b0 + a1·b1 + ... with every product and every addition rounded on its own, in
//! that order. So a register holds the sums of different results side by side, never parts
//! of one sum, and there is no fused multiply-add (it rounds once where the sum rounds twice).

/// How wide the vectors are. Plain is ordinary Rust, for processors not listed here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Width {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Sse2,
    #[cfg(target_arch = "x86_64")]
    Avx,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Width {
    /// Every width this processor can run, the widest last.
    pub fn all() -> Vec<Width> {
        #[allow(unused_mut)]
        let mut all = vec![Width::Plain];
        #[cfg(target_arch = "x86_64")]
        {
            all.push(Width::Sse2);
            if is_x86_feature_detected!("avx") {
                all.push(Width::Avx);
                if is_x86_feature_detected!("avx512f") {
                    all.push(Width::Avx512);
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        all.push(Width::Neon);
        all
    }

    pub fn best() -> Width {
        static BEST: std::sync::OnceLock<Width> = std::sync::OnceLock::new();
        *BEST.get_or_init(|| *Width::all().last().unwrap())
    }
}

/// The values of a matrix `block` works on: every `KC` columns of a (rows of b) are taken
/// together, so that a panel of b stays in the processor's first cache.
pub const KC: usize = 256;
/// The most columns of b that go through `few` (rows side by side) instead of `many`.
pub const FEW: usize = 8;
/// Rows of b's panels are copied together when at least this many rows of a use them.
const COPY: usize = 8;

/// The kernels for one vector width and one type of number. $rows: rows of a side by side
/// in the widest kernel; $groups: groups of $lanes rows side by side for one column.
macro_rules! kernels {
    ($name:ident, $(#[$on:meta])*, $t:ty, $v:ty, $lanes:literal, $rows:literal, $groups:literal, $quad:literal,
     $arch:path, $load:expr, $store:expr, $set1:expr, $add:expr, $mul:expr, $turn:item) => {
        mod $name {
            #[allow(unused_imports)]
            use $arch::*;
            const L: usize = $lanes;

            /// R rows of a (sa apart) times C vectors of columns of b (rows sb apart), over k
            /// values, added to what out holds (rows so apart).
            $(#[$on])*
            #[inline]
            fn tile<const R: usize, const C: usize>(a: &[$t], sa: usize, b: &[$t], sb: usize, k: usize,
                                                    out: &mut [$t], so: usize) {
                assert!(k > 0 && a.len() >= (R - 1) * sa + k && b.len() >= (k - 1) * sb + C * L
                        && out.len() >= (R - 1) * so + C * L);
                let (a, b, out) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
                // in bounds: r < R, c < C, p < k, and the lengths asserted above
                unsafe {
                    let mut s: [[$v; C]; R] = std::array::from_fn(|r| std::array::from_fn(|c| $load(out.add(r * so + c * L))));
                    for p in 0..k {
                        for r in 0..R {
                            let w = $set1(*a.add(r * sa + p));
                            for c in 0..C {
                                s[r][c] = $add(s[r][c], $mul(w, $load(b.add(p * sb + c * L))));
                            }
                        }
                    }
                    for r in 0..R {
                        for c in 0..C {
                            $store(out.add(r * so + c * L), s[r][c]);
                        }
                    }
                }
            }

            /// out [n, m] += a [n, k] · b [k, m]; sa, sb: how far the rows of a and b are apart.
            $(#[$on])*
            pub fn many(a: &[$t], sa: usize, n: usize, k: usize, b: &[$t], sb: usize, m: usize, out: &mut [$t]) {
                let mut panel = vec![0 as $t; k * 3 * L];
                let mut j = 0;
                while j < m {
                    let c = (m - j).div_ceil(L).min(3);
                    let (wide, w) = (c * L, (c * L).min(m - j));
                    let (bp, sp) = if n < super::COPY && w == wide {
                        (&b[j..], sb)
                    } else {
                        // columns that are not there are zeros, and their sums are thrown away
                        for (to, from) in panel.chunks_exact_mut(wide).zip(b[j..].chunks(sb)) {
                            to[..w].copy_from_slice(&from[..w]);
                            to[w..].fill(0 as $t);
                        }
                        (&panel[..], wide)
                    };
                    let mut i = 0;
                    while i < n {
                        let r = match n - i {
                            x if x >= 8 && c == 1 => 8,
                            x if x >= $rows => $rows,
                            x if x >= 4 => 4,
                            x if x >= 2 => 2,
                            _ => 1,
                        };
                        let mut edge = [0 as $t; 8 * 3 * L];
                        let (to, so) = if w == wide {
                            (&mut out[i * m + j..], m)
                        } else {
                            for x in 0..r {
                                edge[x * wide..x * wide + w].copy_from_slice(&out[(i + x) * m + j..(i + x) * m + j + w]);
                            }
                            (&mut edge[..], wide)
                        };
                        let rows = &a[i * sa..];
                        match (r, c) {
                            (8, 1) => tile::<8, 1>(rows, sa, bp, sp, k, to, so),
                            (4, 1) => tile::<4, 1>(rows, sa, bp, sp, k, to, so),
                            (2, 1) => tile::<2, 1>(rows, sa, bp, sp, k, to, so),
                            (1, 1) => tile::<1, 1>(rows, sa, bp, sp, k, to, so),
                            (4, 2) => tile::<4, 2>(rows, sa, bp, sp, k, to, so),
                            (2, 2) => tile::<2, 2>(rows, sa, bp, sp, k, to, so),
                            (1, 2) => tile::<1, 2>(rows, sa, bp, sp, k, to, so),
                            (4, 3) => tile::<4, 3>(rows, sa, bp, sp, k, to, so),
                            (2, 3) => tile::<2, 3>(rows, sa, bp, sp, k, to, so),
                            (1, 3) => tile::<1, 3>(rows, sa, bp, sp, k, to, so),
                            (_, 2) => tile::<$rows, 2>(rows, sa, bp, sp, k, to, so),
                            _ => tile::<$rows, 3>(rows, sa, bp, sp, k, to, so),
                        }
                        if w != wide {
                            for x in 0..r {
                                out[(i + x) * m + j..(i + x) * m + j + w].copy_from_slice(&edge[x * wide..x * wide + w]);
                            }
                        }
                        i += r;
                    }
                    j += wide;
                }
            }

            /// The next values of L rows of a, a register for each place in the rows.
            $turn

            /// G groups of L rows of a (row starts in `at`) times M columns of x (k rows of
            /// M values), added to the sums s. A lane is a row.
            $(#[$on])*
            #[inline]
            fn lanes<const G: usize, const M: usize>(a: &[$t], at: [[usize; L]; G], k: usize, x: &[$t], s: &mut [[[$t; L]; M]; G]) {
                assert!(at.iter().flatten().all(|o| o + k <= a.len()) && x.len() >= k * M);
                let whole = k - k % $quad;
                // in bounds: every row start + k is inside a, and x holds k * M values
                unsafe {
                    let (a, x) = (a.as_ptr(), x.as_ptr());
                    let mut v: [[$v; M]; G] = std::array::from_fn(|g| std::array::from_fn(|j| $load(s[g][j].as_ptr())));
                    let mut p = 0;
                    while p < whole {
                        for g in 0..G {
                            let w = turn(a, &at[g], p);
                            for (q, w) in w.into_iter().enumerate() {
                                for j in 0..M {
                                    v[g][j] = $add(v[g][j], $mul(w, $set1(*x.add((p + q) * M + j))));
                                }
                            }
                        }
                        p += $quad;
                    }
                    for g in 0..G {
                        for j in 0..M {
                            $store(s[g][j].as_mut_ptr(), v[g][j]);
                        }
                    }
                }
                for p in whole..k {
                    for g in 0..G {
                        for j in 0..M {
                            for l in 0..L {
                                s[g][j][l] = s[g][j][l] + a[at[g][l] + p] * x[p * M + j];
                            }
                        }
                    }
                }
            }

            /// out [n, m] += a [n, k] · x [k, m] for m up to FEW: many rows side by side.
            $(#[$on])*
            pub fn few(a: &[$t], sa: usize, n: usize, k: usize, x: &[$t], m: usize, out: &mut [$t]) {
                match m {
                    1 => few_of::<$groups, 1>(a, sa, n, k, x, out),
                    2 => few_of::<1, 2>(a, sa, n, k, x, out),
                    3 => few_of::<1, 3>(a, sa, n, k, x, out),
                    4 => few_of::<1, 4>(a, sa, n, k, x, out),
                    5 => few_of::<1, 5>(a, sa, n, k, x, out),
                    6 => few_of::<1, 6>(a, sa, n, k, x, out),
                    7 => few_of::<1, 7>(a, sa, n, k, x, out),
                    8 => few_of::<1, 8>(a, sa, n, k, x, out),
                    _ => unreachable!(),
                }
            }

            $(#[$on])*
            fn few_of<const G: usize, const M: usize>(a: &[$t], sa: usize, n: usize, k: usize, x: &[$t], out: &mut [$t]) {
                let mut i = 0;
                while i < n {
                    if n - i >= G * L {
                        rows_of::<G, M>(a, sa, i, G * L, k, x, out);
                        i += G * L;
                    } else if n - i >= 4.min(L) {
                        rows_of::<1, M>(a, sa, i, L.min(n - i), k, x, out);
                        i += L.min(n - i);
                    } else {
                        let row = &a[i * sa..i * sa + k];
                        for (j, s) in out[i * M..(i + 1) * M].iter_mut().enumerate() {
                            *s = row.iter().zip(x[j..].iter().step_by(M)).fold(*s, |s, (w, x)| s + *w * *x);
                        }
                        i += 1;
                    }
                }
            }

            /// n rows from row i on, at most G * L; a row that is not there is the last one
            /// again, and its sums are thrown away.
            $(#[$on])*
            #[inline]
            fn rows_of<const G: usize, const M: usize>(a: &[$t], sa: usize, i: usize, n: usize, k: usize, x: &[$t], out: &mut [$t]) {
                let mut s = [[[0 as $t; L]; M]; G];
                for (r, o) in out[i * M..(i + n) * M].iter().enumerate() {
                    s[r / M / L][r % M][r / M % L] = *o;
                }
                let at = std::array::from_fn(|g| std::array::from_fn(|l| (i + (g * L + l).min(n - 1)) * sa));
                lanes::<G, M>(a, at, k, x, &mut s);
                for (r, o) in out[i * M..(i + n) * M].iter_mut().enumerate() {
                    *o = s[r / M / L][r % M][r / M % L];
                }
            }
        }
    };
}

/// Four rows of four numbers, turned: the first numbers of all rows, the second, ...
/// ($lo, $hi: unpack; $pair: the two halves put together, $x and $y picking which).
#[cfg(target_arch = "x86_64")]
macro_rules! turned {
    ($r:expr, $lo:ident, $hi:ident, $shuf:ident) => {{
        let [a, b, c, d] = $r;
        let (t0, t1, t2, t3) = ($lo(a, b), $lo(c, d), $hi(a, b), $hi(c, d));
        [$shuf::<0x44>(t0, t1), $shuf::<0xee>(t0, t1), $shuf::<0x44>(t2, t3), $shuf::<0xee>(t2, t3)]
    }};
}

macro_rules! plain {
    ($name:ident, $t:ty, $n:literal) => {
        kernels!($name, , $t, [$t; $n], $n, 4, 2, 1, std::array,
                 |p: *const $t| p.cast::<[$t; $n]>().read_unaligned(), |p: *mut $t, v: [$t; $n]| p.cast::<[$t; $n]>().write_unaligned(v),
                 |x: $t| [x; $n], |a: [$t; $n], b: [$t; $n]| -> [$t; $n] { from_fn(|i| a[i] + b[i]) },
                 |a: [$t; $n], b: [$t; $n]| -> [$t; $n] { from_fn(|i| a[i] * b[i]) },
                 unsafe fn turn(a: *const $t, at: &[usize; $n], p: usize) -> [[$t; $n]; 1] {
                     [from_fn(|l| *a.add(at[l] + p))]
                 });
    };
}
plain!(plain32, f32, 4);
plain!(plain64, f64, 2);

#[cfg(target_arch = "x86_64")]
kernels!(sse32, , f32, __m128, 4, 4, 2, 4, std::arch::x86_64,
    _mm_loadu_ps, _mm_storeu_ps, _mm_set1_ps, _mm_add_ps, _mm_mul_ps,
    #[inline]
    unsafe fn turn(a: *const f32, at: &[usize; 4], p: usize) -> [__m128; 4] {
        let r: [__m128; 4] = std::array::from_fn(|r| _mm_loadu_ps(a.add(at[r] + p)));
        turned!(r, _mm_unpacklo_ps, _mm_unpackhi_ps, _mm_shuffle_ps)
    });

#[cfg(target_arch = "x86_64")]
kernels!(sse64, , f64, __m128d, 2, 4, 4, 2, std::arch::x86_64,
    _mm_loadu_pd, _mm_storeu_pd, _mm_set1_pd, _mm_add_pd, _mm_mul_pd,
    #[inline]
    unsafe fn turn(a: *const f64, at: &[usize; 2], p: usize) -> [__m128d; 2] {
        let (x, y) = (_mm_loadu_pd(a.add(at[0] + p)), _mm_loadu_pd(a.add(at[1] + p)));
        [_mm_unpacklo_pd(x, y), _mm_unpackhi_pd(x, y)]
    });

#[cfg(target_arch = "x86_64")]
kernels!(avx32, #[target_feature(enable = "avx")], f32, __m256, 8, 4, 2, 4, std::arch::x86_64,
    _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps, _mm256_add_ps, _mm256_mul_ps,
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn turn(a: *const f32, at: &[usize; 8], p: usize) -> [__m256; 4] {
        // rows r and r + 4 in the two halves of a register
        let mut r = [_mm256_setzero_ps(); 4];
        for l in 0..4 {
            let low = _mm256_castps128_ps256(_mm_loadu_ps(a.add(at[l] + p)));
            r[l] = _mm256_insertf128_ps::<1>(low, _mm_loadu_ps(a.add(at[l + 4] + p)));
        }
        turned!(r, _mm256_unpacklo_ps, _mm256_unpackhi_ps, _mm256_shuffle_ps)
    });

#[cfg(target_arch = "x86_64")]
kernels!(avx64, #[target_feature(enable = "avx")], f64, __m256d, 4, 4, 4, 2, std::arch::x86_64,
    _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd, _mm256_add_pd, _mm256_mul_pd,
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn turn(a: *const f64, at: &[usize; 4], p: usize) -> [__m256d; 2] {
        let mut r = [_mm256_setzero_pd(); 2];
        for l in 0..2 {
            let low = _mm256_castpd128_pd256(_mm_loadu_pd(a.add(at[l] + p)));
            r[l] = _mm256_insertf128_pd::<1>(low, _mm_loadu_pd(a.add(at[l + 2] + p)));
        }
        [_mm256_unpacklo_pd(r[0], r[1]), _mm256_unpackhi_pd(r[0], r[1])]
    });

#[cfg(target_arch = "x86_64")]
kernels!(avx512_32, #[target_feature(enable = "avx512f")], f32, __m512, 16, 8, 2, 4, std::arch::x86_64,
    _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps, _mm512_add_ps, _mm512_mul_ps,
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn turn(a: *const f32, at: &[usize; 16], p: usize) -> [__m512; 4] {
        // rows r, r + 4, r + 8 and r + 12 in the four quarters of a register
        let mut r = [_mm512_setzero_ps(); 4];
        for l in 0..4 {
            let x = _mm512_castps128_ps512(_mm_loadu_ps(a.add(at[l] + p)));
            let x = _mm512_insertf32x4::<1>(x, _mm_loadu_ps(a.add(at[l + 4] + p)));
            let x = _mm512_insertf32x4::<2>(x, _mm_loadu_ps(a.add(at[l + 8] + p)));
            r[l] = _mm512_insertf32x4::<3>(x, _mm_loadu_ps(a.add(at[l + 12] + p)));
        }
        turned!(r, _mm512_unpacklo_ps, _mm512_unpackhi_ps, _mm512_shuffle_ps)
    });

#[cfg(target_arch = "x86_64")]
kernels!(avx512_64, #[target_feature(enable = "avx512f")], f64, __m512d, 8, 8, 4, 2, std::arch::x86_64,
    _mm512_loadu_pd, _mm512_storeu_pd, _mm512_set1_pd, _mm512_add_pd, _mm512_mul_pd,
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn turn(a: *const f64, at: &[usize; 8], p: usize) -> [__m512d; 2] {
        let two = |l: usize| _mm_castpd_ps(_mm_loadu_pd(a.add(at[l] + p)));
        let mut r = [_mm512_setzero_pd(); 2];
        for l in 0..2 {
            let x = _mm512_castps128_ps512(two(l));
            let x = _mm512_insertf32x4::<1>(x, two(l + 2));
            let x = _mm512_insertf32x4::<2>(x, two(l + 4));
            r[l] = _mm512_castps_pd(_mm512_insertf32x4::<3>(x, two(l + 6)));
        }
        [_mm512_unpacklo_pd(r[0], r[1]), _mm512_unpackhi_pd(r[0], r[1])]
    });

#[cfg(target_arch = "aarch64")]
kernels!(neon32, , f32, float32x4_t, 4, 8, 4, 4, std::arch::aarch64,
    vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32, vmulq_f32,
    #[inline]
    unsafe fn turn(a: *const f32, at: &[usize; 4], p: usize) -> [float32x4_t; 4] {
        let r: [float32x4_t; 4] = std::array::from_fn(|r| vld1q_f32(a.add(at[r] + p)));
        let t0 = vreinterpretq_f64_f32(vzip1q_f32(r[0], r[1])); // r0_0 r1_0 r0_1 r1_1
        let t1 = vreinterpretq_f64_f32(vzip1q_f32(r[2], r[3]));
        let t2 = vreinterpretq_f64_f32(vzip2q_f32(r[0], r[1]));
        let t3 = vreinterpretq_f64_f32(vzip2q_f32(r[2], r[3]));
        [vreinterpretq_f32_f64(vzip1q_f64(t0, t1)), vreinterpretq_f32_f64(vzip2q_f64(t0, t1)),
         vreinterpretq_f32_f64(vzip1q_f64(t2, t3)), vreinterpretq_f32_f64(vzip2q_f64(t2, t3))]
    });

#[cfg(target_arch = "aarch64")]
kernels!(neon64, , f64, float64x2_t, 2, 8, 4, 2, std::arch::aarch64,
    vld1q_f64, vst1q_f64, vdupq_n_f64, vaddq_f64, vmulq_f64,
    #[inline]
    unsafe fn turn(a: *const f64, at: &[usize; 2], p: usize) -> [float64x2_t; 2] {
        let (x, y) = (vld1q_f64(a.add(at[0] + p)), vld1q_f64(a.add(at[1] + p)));
        [vzip1q_f64(x, y), vzip2q_f64(x, y)]
    });

/// A type of number products are worked out in, f32 or f64.
pub trait Real: Copy + Default + Send + Sync {
    /// out [n, m] += a [n, k] · b [k, m]; sa, sb: how far the rows of a and b are apart.
    fn add_product(w: Width, a: &[Self], sa: usize, n: usize, k: usize, b: &[Self], sb: usize, m: usize, out: &mut [Self]);
}

macro_rules! real {
    ($t:ty, $plain:ident, $sse:ident, $avx:ident, $avx512:ident, $neon:ident) => {
        impl Real for $t {
            fn add_product(w: Width, a: &[$t], sa: usize, n: usize, k: usize, b: &[$t], sb: usize, m: usize, out: &mut [$t]) {
                if n == 0 || k == 0 || m == 0 {
                    return;
                }
                macro_rules! go {
                    ($of:ident) => {
                        if m <= FEW && sb == m { $of::few(a, sa, n, k, b, m, out) } else { $of::many(a, sa, n, k, b, sb, m, out) }
                    };
                }
                match w {
                    Width::Plain => go!($plain),
                    #[cfg(target_arch = "x86_64")]
                    Width::Sse2 => go!($sse),
                    // Width::all lists these two only where the processor has them
                    #[cfg(target_arch = "x86_64")]
                    Width::Avx => unsafe { go!($avx) },
                    #[cfg(target_arch = "x86_64")]
                    Width::Avx512 => unsafe { go!($avx512) },
                    #[cfg(target_arch = "aarch64")]
                    Width::Neon => go!($neon),
                }
            }
        }
    };
}
real!(f32, plain32, sse32, avx32, avx512_32, neon32);
real!(f64, plain64, sse64, avx64, avx512_64, neon64);

/// out[i] = q[i] × scale: the compiler makes the vectors, as wide as each version may use.
#[inline(always)]
fn scale_all(q: &[i8], scale: f32, out: &mut [f32]) {
    for (o, q) in out.iter_mut().zip(q) {
        *o = *q as f32 * scale;
    }
}

pub fn scaled(w: Width, q: &[i8], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    fn avx(q: &[i8], scale: f32, out: &mut [f32]) {
        scale_all(q, scale, out)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    fn avx512(q: &[i8], scale: f32, out: &mut [f32]) {
        scale_all(q, scale, out)
    }
    match w {
        // Width::all lists these two only where the processor has them
        #[cfg(target_arch = "x86_64")]
        Width::Avx => unsafe { avx(q, scale, out) },
        #[cfg(target_arch = "x86_64")]
        Width::Avx512 => unsafe { avx512(q, scale, out) },
        _ => scale_all(q, scale, out),
    }
}

/// Each byte's four 2-bit codes as the values c - 1, as f32 (decision 149).
fn code_table() -> &'static [[f32; 4]; 256] {
    static T: std::sync::OnceLock<[[f32; 4]; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|b| std::array::from_fn(|v| ((b >> (2 * v)) & 3) as f32 - 1.0)))
}

/// Four rows' folds over one group (ternary_times): lane l of a row adds the
/// products of its values l, l + 4, ... with x in order, then ((L0 + L1) + L2) + L3.
#[cfg(target_arch = "x86_64")]
pub fn ternary_folds(b: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let t = code_table();
    let mut out = [0f32; 4];
    unsafe {
        let mut acc = [_mm_setzero_ps(); 4];
        for j in 0..b[0].len() {
            let xv = _mm_loadu_ps(x.as_ptr().add(4 * j));
            for r in 0..4 {
                acc[r] = _mm_add_ps(acc[r], _mm_mul_ps(_mm_loadu_ps(t[b[r][j] as usize].as_ptr()), xv));
            }
        }
        for r in 0..4 {
            let mut l = [0f32; 4];
            _mm_storeu_ps(l.as_mut_ptr(), acc[r]);
            out[r] = ((l[0] + l[1]) + l[2]) + l[3];
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
pub fn ternary_folds(b: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::*;
    let t = code_table();
    let mut out = [0f32; 4];
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); 4];
        for j in 0..b[0].len() {
            let xv = vld1q_f32(x.as_ptr().add(4 * j));
            for r in 0..4 {
                acc[r] = vaddq_f32(acc[r], vmulq_f32(vld1q_f32(t[b[r][j] as usize].as_ptr()), xv));
            }
        }
        for r in 0..4 {
            let mut l = [0f32; 4];
            vst1q_f32(l.as_mut_ptr(), acc[r]);
            out[r] = ((l[0] + l[1]) + l[2]) + l[3];
        }
    }
    out
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn ternary_folds(b: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
    let t = code_table();
    let mut out = [0f32; 4];
    for r in 0..4 {
        let mut l = [0f32; 4];
        for j in 0..b[r].len() {
            for v in 0..4 {
                l[v] = l[v] + t[b[r][j] as usize][v] * x[4 * j + v];
            }
        }
        out[r] = ((l[0] + l[1]) + l[2]) + l[3];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Real, Width, FEW, KC};

    /// Numbers of every kind: ordinary ones, and one in eight a NaN, an infinity, a zero of
    /// either sign, a subnormal number or one near the largest.
    fn values(n: usize, seed: u64, odd: bool) -> Vec<f64> {
        let mut x = seed.wrapping_mul(0x9e3779b97f4a7c15) + 1;
        let strange = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1e-45, -3e-39, 3e38].map(|v| v as f64);
        (0..n).map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((x >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 3.0;
            if odd && (x >> 20) % 8 == 0 { strange[(x >> 32) as usize % 8] } else { v }
        }).collect()
    }

    macro_rules! same {
        ($t:ty, $w:expr, $n:expr, $k:expr, $m:expr, $odd:expr) => {{
            let (n, k, m) = ($n, $k, $m);
            // rows of a and b two values further apart than they are long
            let (sa, sb) = if m <= FEW { (k + 2, m) } else { (k + 2, m + 2) };
            // (with strange numbers in one place of eight, long sums are all NaN: there they are
            // in a only, and rare in long rows)
            let a: Vec<$t> = values(n * sa, (n + k) as u64, $odd && k < 20).iter().map(|v| *v as $t).collect();
            let b: Vec<$t> = values(k * sb, (m + 7) as u64, $odd && k < 6).iter().map(|v| *v as $t).collect();
            let mut got: Vec<$t> = values(n * m, 5, false).iter().map(|v| *v as $t).collect();
            let start = got.clone();
            <$t>::add_product($w, &a, sa, n, k, &b, sb, m, &mut got);
            for i in 0..n {
                for j in 0..m {
                    let s = (0..k).fold(start[i * m + j], |s, p| s + a[i * sa + p] * b[p * sb + j]);
                    let g = got[i * m + j];
                    assert!(g.to_bits() == s.to_bits() || (g.is_nan() && s.is_nan()),
                            "{:?} {} {}x{}x{} at {}, {}: {} and not {}", $w, stringify!($t), n, k, m, i, j, g, s);
                }
            }
        }};
    }

    #[test]
    fn every_width_gives_the_plain_sums() {
        eprintln!("vector widths tested here: {:?}", Width::all());
        for w in Width::all() {
            for odd in [false, true] {
                // every place where a row, a column or a value of a row is left over
                for n in (1..=18).chain([31, 32, 33, 35, 47, 64, 65, 67]) {
                    for m in (1..=18).chain([23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 65, 95, 97]) {
                        for k in [1, 2, 3, 4, 5, 7, 8, 9, 17] {
                            same!(f32, w, n, k, m, odd);
                            same!(f64, w, n, k, m, odd);
                        }
                    }
                }
                for k in [KC - 1, KC, KC + 1, 1000] {
                    for (n, m) in [(1, 1), (5, 1), (32, 1), (33, 2), (17, 3), (16, 4), (9, 5), (19, 50)] {
                        same!(f32, w, n, k, m, odd);
                        same!(f64, w, n, k, m, odd);
                    }
                }
            }
        }
    }

    #[test]
    fn subnormal_products_are_kept() {
        for w in Width::all() {
            for m in [1, 2, 48] {
                let (a, b) = (vec![1e-30f32; 32 * 9], vec![2e-14f32; 9 * m]);
                let mut out = vec![0f32; 32 * m];
                f32::add_product(w, &a, 9, 32, 9, &b, m, m, &mut out);
                let s = (0..9).fold(0f32, |s, _| s + 1e-30 * 2e-14);
                assert!(s > 0.0 && s < f32::MIN_POSITIVE && out.iter().all(|x| x.to_bits() == s.to_bits()), "{:?}", w);
            }
        }
    }

    #[test]
    #[should_panic]
    fn a_product_past_the_end_is_refused() {
        f32::add_product(Width::best(), &[1.0; 63], 8, 8, 8, &[1.0; 8 * 48], 48, 48, &mut [0.0; 8 * 48]);
    }

    /// cargo test --release speeds -- --ignored --nocapture: thousand millions of products a
    /// second for every width.
    #[test]
    #[ignore]
    fn speeds() {
        macro_rules! speed {
            ($t:ty) => {
                for &(n, k, m) in &[(128, 256, 1024), (128, 256, 48), (128, 256, 8), (32, 576, 1), (32, 576, 2), (32, 576, 4), (32, 576, 5), (32, 576, 8), (32, 576, 9), (32, 576, 17), (8, 576, 1024), (1, 576, 1024), (4, 576, 100)] {
                    let (a, b) = (vec![0.5 as $t; n * k], vec![0.25 as $t; k * m]);
                    print!("{} {:4} x {} x {:4}", stringify!($t), n, k, m);
                    for w in Width::all() {
                        let mut out = vec![0 as $t; n * m];
                        let (mut best, times) = (f64::MAX, 20_000_000 / (n * k * m) + 1);
                        for _ in 0..7 {
                            let t = std::time::Instant::now();
                            for _ in 0..times {
                                <$t>::add_product(w, &a, k, n, k, &b, m, m, std::hint::black_box(&mut out));
                            }
                            best = best.min(t.elapsed().as_secs_f64() / times as f64);
                        }
                        print!("  {:?} {:.1}", w, (n * k * m) as f64 / best / 1e9);
                    }
                    println!();
                }
            };
        }
        speed!(f32);
        speed!(f64);
    }
}
