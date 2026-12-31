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
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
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

/// How many columns of a (rows of b) are taken together: a panel of b then stays in the
/// processor's first cache.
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
                let mut panel = Vec::new();
                // (one row alone has registers to spare)
                let most = if n == 1 { 4 } else { 3 };
                let mut j = 0;
                while j < m {
                    let c = (m - j).div_ceil(L).min(most);
                    let (wide, w) = (c * L, (c * L).min(m - j));
                    let (bp, sp) = if n < super::COPY && w == wide {
                        (&b[j..], sb)
                    } else {
                        panel.resize(k * most * L, 0 as $t);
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
                        let mut edge = [0 as $t; 8 * 4 * L];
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
                            (1, 4) => tile::<1, 4>(rows, sa, bp, sp, k, to, so),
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
                            if p * size_of::<$t>() % 64 == 0 {
                                for o in &at[g] {
                                    super::soon(a.wrapping_add(o + p + 256 / size_of::<$t>()) as *const u8);
                                }
                            }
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

// (one group of rows: 32 rows a power of two apart fall on the same places in the first cache)
#[cfg(target_arch = "x86_64")]
kernels!(avx512_32, #[target_feature(enable = "avx512f")], f32, __m512, 16, 8, 1, 4, std::arch::x86_64,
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

// (eight rows need more registers than there are: half as fast as four)
#[cfg(target_arch = "aarch64")]
kernels!(neon32, , f32, float32x4_t, 4, 4, 4, 4, std::arch::aarch64,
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
kernels!(neon64, , f64, float64x2_t, 2, 4, 4, 2, std::arch::aarch64,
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
                // for many columns the rows of a are read again and again: put together, they
                // stay in the cache and in a few pages of memory
                let mut together = Vec::new();
                let (a, sa) = if m >= 256 && sa > k && n >= COPY {
                    together.reserve_exact(n * k);
                    a.chunks(sa).take(n).for_each(|row| together.extend_from_slice(&row[..k]));
                    (&together[..], k)
                } else {
                    (a, sa)
                };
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

/// Weights stored in 8 or 4 bits times a few columns, without making them f32 in memory
/// first (decision 341): sixteen bytes of each of L rows are turned in registers, so that a
/// register holds one byte of every row. A byte is put in the top of a 32-bit integer, not
/// moved down: the number is then 2^24 times too large (a 4-bit one 2^28), which is exact, and
/// the row's scale is that much smaller, which is exact too (`stored` sees to it). So their
/// product is rounded as q × scale is, and the sums are the plain ones.
macro_rules! stored {
    ($name:ident, $(#[$on:meta])*, $wide:ident, $v:ty, $i:ty, $lanes:literal, $groups:literal,
     $set1:expr, $load:expr, $store:expr, $add:expr, $mul:expr, $turn:item, $column:item) => {
        mod $name {
            use super::*;
            #[allow(unused_imports)]
            use super::$wide::*;
            const L: usize = $lanes;

            /// Sixteen bytes of each row from place p on, a register for four places.
            $turn

            /// The place j of c's four: 0, the bytes; 1, their low halves; 2, their high ones.
            $column

            /// Rows of a that start at the bytes `at`, `len` bytes of each, times x (M columns
            /// for each value), added to s. BITS: 8, or 4 (two values a byte, the low half first).
            $(#[$on])*
            #[inline]
            fn lanes<const G: usize, const M: usize, const BITS: usize>(a: &[u8], at: &[[usize; L]; G], len: usize, ahead: usize,
                                                                       scale: &[[f32; L]; G], x: &[f32], s: &mut [[[f32; L]; M]; G]) {
                let two = 8 / BITS;
                assert!(len % 16 == 0 && at.iter().flatten().all(|o| o + len <= a.len()) && x.len() >= len * two * M);
                // in bounds: every row start + len is inside a, and x holds len * two * M values
                unsafe {
                    let (a, x) = (a.as_ptr(), x.as_ptr());
                    let mut v: [[$v; M]; G] = std::array::from_fn(|g| std::array::from_fn(|j| $load(s[g][j].as_ptr())));
                    let sc: [$v; G] = std::array::from_fn(|g| $load(scale[g].as_ptr()));
                    for p in (0..len).step_by(16) {
                        for g in 0..G {
                            if p % 64 == 0 {
                                for o in &at[g] {
                                    super::soon(a.wrapping_add(o + p + ahead));
                                }
                            }
                            for (four, c) in turn(a, &at[g], p).into_iter().enumerate() {
                                for q in 0..4 * two {
                                    let w = $mul(column(c, q / two, if two == 1 { 0 } else { 1 + q % 2 }), sc[g]);
                                    for j in 0..M {
                                        v[g][j] = $add(v[g][j], $mul(w, $set1(*x.add(((p + 4 * four) * two + q) * M + j))));
                                    }
                                }
                            }
                        }
                    }
                    for g in 0..G {
                        for j in 0..M {
                            $store(s[g][j].as_mut_ptr(), v[g][j]);
                        }
                    }
                }
            }

            /// `stored` for M columns.
            $(#[$on])*
            pub fn go<const M: usize, const BITS: usize>(a: &[u8], sa: usize, n: usize, len: usize, sc: &[f32], x: &[f32], out: &mut [f32]) {
                let mut i = 0;
                while i < n {
                    if M == 1 && n - i >= $groups * L {
                        i += rows::<$groups, M, BITS>(a, sa, i, $groups * L, len, sc, x, out);
                    } else {
                        i += rows::<1, M, BITS>(a, sa, i, L.min(n - i), len, sc, x, out);
                    }
                }
            }

            $(#[$on])*
            #[inline]
            fn rows<const G: usize, const M: usize, const BITS: usize>(a: &[u8], sa: usize, i: usize, n: usize, len: usize,
                                                                      sc: &[f32], x: &[f32], out: &mut [f32]) -> usize {
                // a row that is not there is the last one again, and its sums are thrown away
                let row = |g: usize, l: usize| i + (g * L + l).min(n - 1);
                let at = std::array::from_fn(|g| std::array::from_fn(|l| row(g, l) * sa));
                let small = if BITS == 8 { 1.0 / (1u32 << 24) as f32 } else { 1.0 / (1u32 << 28) as f32 };
                let scale = std::array::from_fn(|g| std::array::from_fn(|l| sc[row(g, l)] * small));
                let mut s = [[[0f32; L]; M]; G];
                for (r, o) in out[i * M..(i + n) * M].iter().enumerate() {
                    s[r / M / L][r % M][r / M % L] = *o;
                }
                lanes::<G, M, BITS>(a, &at, len, G * L * sa, &scale, x, &mut s);
                for (r, o) in out[i * M..(i + n) * M].iter_mut().enumerate() {
                    *o = s[r / M / L][r % M][r / M % L];
                }
                n
            }
        }
    };
}

/// Asks for the cache line at p, which may be past the end: memory is not touched.
#[inline(always)]
#[allow(unused_variables)]
fn soon(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p as *const i8) }
    #[cfg(target_arch = "aarch64")]
    unsafe { std::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, readonly, preserves_flags)) }
}

/// Where byte j of every four goes: to the top of the 32-bit integers (0x80: a zero).
const fn tops(j: u8) -> [u8; 16] {
    let mut t = [0x80; 16];
    let mut r = 0;
    while r < 4 {
        t[4 * r + 3] = 4 * j + r as u8;
        r += 1;
    }
    t
}
#[allow(dead_code)]
static TOPS: [[u8; 16]; 4] = [tops(0), tops(1), tops(2), tops(3)];

#[cfg(target_arch = "x86_64")]
mod x86 {
    pub use std::arch::x86_64::*;
}
#[cfg(target_arch = "aarch64")]
mod arm {
    pub use std::arch::aarch64::*;
}

/// Four rows of sixteen bytes, turned: [places 0 to 3, 4 to 7, 8 to 11, 12 to 15], each place
/// the four rows' bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn turn_bytes(a: *const u8, at: &[usize], p: usize) -> [std::arch::x86_64::__m128i; 4] {
    use std::arch::x86_64::*;
    let r: [__m128i; 4] = std::array::from_fn(|r| _mm_loadu_si128(a.add(at[r] + p) as *const __m128i));
    let (a0, a1) = (_mm_unpacklo_epi8(r[0], r[1]), _mm_unpackhi_epi8(r[0], r[1]));
    let (b0, b1) = (_mm_unpacklo_epi8(r[2], r[3]), _mm_unpackhi_epi8(r[2], r[3]));
    [_mm_unpacklo_epi16(a0, b0), _mm_unpackhi_epi16(a0, b0), _mm_unpacklo_epi16(a1, b1), _mm_unpackhi_epi16(a1, b1)]
}

#[cfg(target_arch = "x86_64")]
stored!(sse8, , x86, __m128, __m128i, 4, 2, _mm_set1_ps, _mm_loadu_ps, _mm_storeu_ps, _mm_add_ps, _mm_mul_ps,
    #[inline]
    unsafe fn turn(a: *const u8, at: &[usize; 4], p: usize) -> [__m128i; 4] {
        turn_bytes(a, at, p)
    },
    #[inline]
    unsafe fn column(c: __m128i, j: usize, part: usize) -> __m128 {
        let zero = _mm_setzero_si128();
        let half = if j < 2 { _mm_unpacklo_epi8(zero, c) } else { _mm_unpackhi_epi8(zero, c) };
        let top = if j % 2 == 0 { _mm_unpacklo_epi16(zero, half) } else { _mm_unpackhi_epi16(zero, half) };
        _mm_cvtepi32_ps(match part {
            0 => top,
            1 => _mm_slli_epi32::<4>(top),
            _ => _mm_and_si128(top, _mm_set1_epi32(0xf0000000u32 as i32)),
        })
    });

#[cfg(target_arch = "x86_64")]
stored!(avx8, #[target_feature(enable = "avx")], x86, __m256, [__m128i; 2], 8, 2,
    _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_add_ps, _mm256_mul_ps,
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn turn(a: *const u8, at: &[usize; 8], p: usize) -> [[__m128i; 2]; 4] {
        let (x, y) = (turn_bytes(a, &at[..4], p), turn_bytes(a, &at[4..], p));
        [[x[0], y[0]], [x[1], y[1]], [x[2], y[2]], [x[3], y[3]]]
    },
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn column(c: [__m128i; 2], j: usize, part: usize) -> __m256 {
        let to = _mm_loadu_si128(TOPS[j].as_ptr() as *const __m128i);
        let (mut x, mut y) = (_mm_shuffle_epi8(c[0], to), _mm_shuffle_epi8(c[1], to));
        if part == 1 {
            (x, y) = (_mm_slli_epi32::<4>(x), _mm_slli_epi32::<4>(y));
        } else if part == 2 {
            let high = _mm_set1_epi32(0xf0000000u32 as i32);
            (x, y) = (_mm_and_si128(x, high), _mm_and_si128(y, high));
        }
        _mm256_cvtepi32_ps(_mm256_insertf128_si256::<1>(_mm256_castsi128_si256(x), y))
    });

#[cfg(target_arch = "x86_64")]
stored!(avx512_8, #[target_feature(enable = "avx512f,avx512bw")], x86, __m512, __m512i, 16, 2,
    _mm512_set1_ps, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_add_ps, _mm512_mul_ps,
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    unsafe fn turn(a: *const u8, at: &[usize; 16], p: usize) -> [__m512i; 4] {
        let mut r = [_mm512_setzero_si512(); 4];
        for l in 0..4 {
            let row = |r: usize| _mm_loadu_si128(a.add(at[r] + p) as *const __m128i);
            let x = _mm512_castsi128_si512(row(l));
            let x = _mm512_inserti32x4::<1>(x, row(l + 4));
            let x = _mm512_inserti32x4::<2>(x, row(l + 8));
            r[l] = _mm512_inserti32x4::<3>(x, row(l + 12));
        }
        let (a0, a1) = (_mm512_unpacklo_epi8(r[0], r[1]), _mm512_unpackhi_epi8(r[0], r[1]));
        let (b0, b1) = (_mm512_unpacklo_epi8(r[2], r[3]), _mm512_unpackhi_epi8(r[2], r[3]));
        [_mm512_unpacklo_epi16(a0, b0), _mm512_unpackhi_epi16(a0, b0), _mm512_unpacklo_epi16(a1, b1), _mm512_unpackhi_epi16(a1, b1)]
    },
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    unsafe fn column(c: __m512i, j: usize, part: usize) -> __m512 {
        let to = _mm512_broadcast_i32x4(_mm_loadu_si128(TOPS[j].as_ptr() as *const __m128i));
        let top = _mm512_shuffle_epi8(c, to);
        _mm512_cvtepi32_ps(match part {
            0 => top,
            1 => _mm512_slli_epi32::<4>(top),
            _ => _mm512_and_si512(top, _mm512_set1_epi32(0xf0000000u32 as i32)),
        })
    });

#[cfg(target_arch = "aarch64")]
stored!(neon8, , arm, float32x4_t, uint8x16_t, 4, 4, vdupq_n_f32, vld1q_f32, vst1q_f32, vaddq_f32, vmulq_f32,
    #[inline]
    unsafe fn turn(a: *const u8, at: &[usize; 4], p: usize) -> [uint8x16_t; 4] {
        let r: [uint8x16_t; 4] = std::array::from_fn(|r| vld1q_u8(a.add(at[r] + p)));
        let pair = |x: uint8x16_t, y: uint8x16_t| (vreinterpretq_u16_u8(vzip1q_u8(x, y)), vreinterpretq_u16_u8(vzip2q_u8(x, y)));
        let ((a0, a1), (b0, b1)) = (pair(r[0], r[1]), pair(r[2], r[3]));
        [vreinterpretq_u8_u16(vzip1q_u16(a0, b0)), vreinterpretq_u8_u16(vzip2q_u16(a0, b0)),
         vreinterpretq_u8_u16(vzip1q_u16(a1, b1)), vreinterpretq_u8_u16(vzip2q_u16(a1, b1))]
    },
    #[inline]
    unsafe fn column(c: uint8x16_t, j: usize, part: usize) -> float32x4_t {
        let top = vreinterpretq_s32_u8(vqtbl1q_u8(c, vld1q_u8(TOPS[j].as_ptr())));
        vcvtq_f32_s32(match part {
            0 => top,
            1 => vshlq_n_s32::<4>(top),
            _ => vandq_s32(top, vdupq_n_s32(0xf0000000u32 as i32)),
        })
    });

/// 8-bit numbers as bytes.
pub fn bytes(q: &[i8]) -> &[u8] {
    // an i8 and a u8 have the same size and alignment, and every byte is both
    unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q.len()) }
}

/// out [n, m] += the stored integers of n rows (`len` whole bytes each, rows sa bytes apart),
/// each row times its scale, times x [values of a row, m]. How many bytes of
/// each row were done: none when this width, m or a scale is not for these kernels.
pub fn stored(w: Width, bits: u8, a: &[u8], sa: usize, n: usize, len: usize, sc: &[f32], x: &[f32], m: usize, out: &mut [f32]) -> usize {
    let done = len - len % 16;
    // (a scale 2^28 times smaller must still be a normal number)
    if done == 0 || n < 4 || m == 0 || m > FEW || sc[..n].iter().any(|s| *s != 0.0 && s.abs() < 1e-28) {
        return 0;
    }
    macro_rules! columns {
        ($of:ident; $($m:literal)*) => {
            match (m, bits) {
                $(($m, 8) => $of::go::<$m, 8>(a, sa, n, done, sc, x, out),
                  ($m, _) => $of::go::<$m, 4>(a, sa, n, done, sc, x, out),)*
                _ => unreachable!(),
            }
        };
    }
    match w {
        Width::Plain => return 0,
        #[cfg(target_arch = "x86_64")]
        Width::Sse2 => columns!(sse8; 1 2 3 4 5 6 7 8),
        // Width::all lists these two only where the processor has them
        #[cfg(target_arch = "x86_64")]
        Width::Avx => unsafe { columns!(avx8; 1 2 3 4 5 6 7 8) },
        #[cfg(target_arch = "x86_64")]
        Width::Avx512 => unsafe { columns!(avx512_8; 1 2 3 4 5 6 7 8) },
        #[cfg(target_arch = "aarch64")]
        Width::Neon => columns!(neon8; 1 2 3 4 5 6 7 8),
    }
    done
}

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
                    for (n, m) in [(1, 1), (5, 1), (32, 1), (33, 2), (17, 3), (16, 4), (9, 5), (19, 50), (9, 260)] {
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
                for &(n, k, m) in &[(128, 256, 1024), (128, 256, 48), (128, 256, 8), (150_000, 576, 1), (32, 576, 1), (32, 576, 2), (32, 576, 4), (32, 576, 5), (32, 576, 8), (32, 576, 9), (32, 576, 17), (8, 576, 1024), (1, 576, 1024), (4, 576, 100)] {
                    let (a, b) = (vec![0.5 as $t; n * k], vec![0.25 as $t; k * m]);
                    print!("{} {:5} x {} x {:4}", stringify!($t), n, k, m);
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
