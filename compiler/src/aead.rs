//! Sealed files: AES-256-GCM (FIPS 197, NIST SP 800-38D) and ChaCha20-Poly1305 (RFC 8439),
//! written in Rust from the standards' text for `write(path, v, key: k)` and
//! `read(path, key: k)` (docs/README.md, decision 83). The Nunn versions in aios/lotus/
//! are the reference; this is the same mathematics at machine speed, for megabytes of
//! KV cache pages and memory notes.
//!
//! Constant time: no branch and no memory position depends on a key or on the data.
//! AES has no table: on x86-64 chips with AES-NI and PCLMULQDQ the instructions do the
//! rounds and the GHASH products; elsewhere the S-box is worked out (x^254 in GF(2^8) on
//! bit planes, then the affine map, as aes.nn does) and GHASH multiplies bit by bit with
//! masks. Tags are compared by looking at every byte.
//!
//! A sealed file is: "NNSEAL" 0x01 alg (alg 1 = AES-256-GCM, 2 = ChaCha20-Poly1305), a
//! 12-byte random nonce, the ciphertext and the 16-byte tag. The 20 header bytes and the
//! file's own name are the associated data, so a sealed file renamed or swapped for
//! another is refused.

// ------------------------------------------------------------------ ChaCha20 (RFC 8439 2.3)

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn chacha_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut s = [0u32; 16];
    s[0] = 0x61707865;
    s[1] = 0x3320646e;
    s[2] = 0x79622d32;
    s[3] = 0x6b206574;
    for i in 0..8 {
        s[4 + i] = le32(&key[4 * i..]);
    }
    s[12] = counter;
    for i in 0..3 {
        s[13 + i] = le32(&nonce[4 * i..]);
    }
    let s0 = s;
    fn q(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(7);
    }
    for _ in 0..10 {
        q(&mut s, 0, 4, 8, 12);
        q(&mut s, 1, 5, 9, 13);
        q(&mut s, 2, 6, 10, 14);
        q(&mut s, 3, 7, 11, 15);
        q(&mut s, 0, 5, 10, 15);
        q(&mut s, 1, 6, 11, 12);
        q(&mut s, 2, 7, 8, 13);
        q(&mut s, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&s[i].wrapping_add(s0[i]).to_le_bytes());
    }
    out
}

/// data ^= the ChaCha20 key stream from block `counter` on.
pub fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &mut [u8]) {
    for (i, chunk) in data.chunks_mut(64).enumerate() {
        let ks = chacha_block(key, counter.wrapping_add(i as u32), nonce);
        for (x, k) in chunk.iter_mut().zip(ks.iter()) {
            *x ^= k;
        }
    }
}

// ------------------------------------------------------------------ Poly1305 (RFC 8439 2.5)

/// Poly1305 on 26-bit limbs; the final reduction chooses with a mask.
pub fn poly1305(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    const M: u32 = 0x3ffffff;
    let r0 = le32(&key[0..]) & 0x3ffffff;
    let r1 = (le32(&key[3..]) >> 2) & 0x3ffff03;
    let r2 = (le32(&key[6..]) >> 4) & 0x3ffc0ff;
    let r3 = (le32(&key[9..]) >> 6) & 0x3f03fff;
    let r4 = (le32(&key[12..]) >> 8) & 0x00fffff;
    let (s1, s2, s3, s4) = (r1 * 5, r2 * 5, r3 * 5, r4 * 5);
    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for chunk in msg.chunks(16) {
        let mut b = [0u8; 17];
        b[..chunk.len()].copy_from_slice(chunk);
        b[chunk.len()] = 1;
        let hibit = if chunk.len() == 16 { 1u32 << 24 } else { 0 };
        h0 += le32(&b[0..]) & M;
        h1 += (le32(&b[3..]) >> 2) & M;
        h2 += (le32(&b[6..]) >> 4) & M;
        h3 += (le32(&b[9..]) >> 6) & M;
        h4 += (le32(&b[12..]) >> 8) | hibit;
        let m = |a: u32, b: u32| a as u64 * b as u64;
        let d0 = m(h0, r0) + m(h1, s4) + m(h2, s3) + m(h3, s2) + m(h4, s1);
        let mut d1 = m(h0, r1) + m(h1, r0) + m(h2, s4) + m(h3, s3) + m(h4, s2);
        let mut d2 = m(h0, r2) + m(h1, r1) + m(h2, r0) + m(h3, s4) + m(h4, s3);
        let mut d3 = m(h0, r3) + m(h1, r2) + m(h2, r1) + m(h3, r0) + m(h4, s4);
        let mut d4 = m(h0, r4) + m(h1, r3) + m(h2, r2) + m(h3, r1) + m(h4, r0);
        let mut c = d0 >> 26;
        h0 = d0 as u32 & M;
        d1 += c;
        c = d1 >> 26;
        h1 = d1 as u32 & M;
        d2 += c;
        c = d2 >> 26;
        h2 = d2 as u32 & M;
        d3 += c;
        c = d3 >> 26;
        h3 = d3 as u32 & M;
        d4 += c;
        c = d4 >> 26;
        h4 = d4 as u32 & M;
        h0 += c as u32 * 5;
        let c = h0 >> 26;
        h0 &= M;
        h1 += c;
    }
    let mut c = h1 >> 26;
    h1 &= M;
    h2 += c;
    c = h2 >> 26;
    h2 &= M;
    h3 += c;
    c = h3 >> 26;
    h3 &= M;
    h4 += c;
    c = h4 >> 26;
    h4 &= M;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= M;
    h1 += c;
    // g = h + 5 - 2^130; keep h when that is negative
    let mut g0 = h0.wrapping_add(5);
    c = g0 >> 26;
    g0 &= M;
    let mut g1 = h1.wrapping_add(c);
    c = g1 >> 26;
    g1 &= M;
    let mut g2 = h2.wrapping_add(c);
    c = g2 >> 26;
    g2 &= M;
    let mut g3 = h3.wrapping_add(c);
    c = g3 >> 26;
    g3 &= M;
    let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);
    let keep_g = (g4 >> 31).wrapping_sub(1); // all ones when g4 >= 0
    h0 = (h0 & !keep_g) | (g0 & keep_g);
    h1 = (h1 & !keep_g) | (g1 & keep_g);
    h2 = (h2 & !keep_g) | (g2 & keep_g);
    h3 = (h3 & !keep_g) | (g3 & keep_g);
    h4 = (h4 & !keep_g) | (g4 & keep_g);
    let w0 = h0 | (h1 << 26);
    let w1 = (h1 >> 6) | (h2 << 20);
    let w2 = (h2 >> 12) | (h3 << 14);
    let w3 = (h3 >> 18) | (h4 << 8);
    let mut f = w0 as u64 + le32(&key[16..]) as u64;
    let o0 = f as u32;
    f = w1 as u64 + le32(&key[20..]) as u64 + (f >> 32);
    let o1 = f as u32;
    f = w2 as u64 + le32(&key[24..]) as u64 + (f >> 32);
    let o2 = f as u32;
    f = w3 as u64 + le32(&key[28..]) as u64 + (f >> 32);
    let o3 = f as u32;
    let mut out = [0u8; 16];
    for (i, w) in [o0, o1, o2, o3].iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn chacha_mac(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let block = chacha_block(key, 0, nonce);
    let otk: [u8; 32] = block[..32].try_into().unwrap();
    let mut m = Vec::with_capacity(aad.len() + ct.len() + 48);
    m.extend_from_slice(aad);
    m.resize(m.len() + (16 - aad.len() % 16) % 16, 0);
    m.extend_from_slice(ct);
    m.resize(m.len() + (16 - ct.len() % 16) % 16, 0);
    m.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    m.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    poly1305(&otk, &m)
}

/// ChaCha20-Poly1305 (RFC 8439 2.8): the ciphertext followed by the 16-byte tag.
pub fn chacha_seal(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], plain: &[u8]) -> Vec<u8> {
    let mut out = plain.to_vec();
    chacha20_xor(key, 1, nonce, &mut out);
    let tag = chacha_mac(key, nonce, aad, &out);
    out.extend_from_slice(&tag);
    out
}

pub fn chacha_open(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], sealed: &[u8]) -> Option<Vec<u8>> {
    if sealed.len() < 16 {
        return None;
    }
    let (ct, tag) = sealed.split_at(sealed.len() - 16);
    if !same(&chacha_mac(key, nonce, aad, ct), tag) {
        return None;
    }
    let mut out = ct.to_vec();
    chacha20_xor(key, 1, nonce, &mut out);
    Some(out)
}

/// Equal, by looking at every byte (no early exit).
pub fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for (x, y) in a.iter().zip(b) {
        d |= x ^ y;
    }
    std::hint::black_box(d) == 0
}

// ------------------------------------------------------------------ AES-256 (FIPS 197)

/// The AES S-box of every byte of b (at most 64), worked out with no table: bit i of byte
/// j is bit j of plane i, so each AND or XOR below works on all bytes at once.
fn sub_bytes(b: &mut [u8]) {
    debug_assert!(b.len() <= 64);
    let mut x = [0u64; 8];
    for (j, &v) in b.iter().enumerate() {
        for (i, p) in x.iter_mut().enumerate() {
            *p |= (((v >> i) & 1) as u64) << j;
        }
    }
    fn reduce(c: &mut [u64; 15]) -> [u64; 8] {
        // x^8 = x^4 + x^3 + x + 1 (0x11b)
        for k in (8..15).rev() {
            let t = c[k];
            c[k - 8] ^= t;
            c[k - 7] ^= t;
            c[k - 5] ^= t;
            c[k - 4] ^= t;
        }
        [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]
    }
    fn mul(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
        let mut c = [0u64; 15];
        for i in 0..8 {
            for j in 0..8 {
                c[i + j] ^= a[i] & b[j];
            }
        }
        reduce(&mut c)
    }
    fn sq(a: &[u64; 8]) -> [u64; 8] {
        let mut c = [0u64; 15];
        for i in 0..8 {
            c[2 * i] = a[i];
        }
        reduce(&mut c)
    }
    // x^254 = x^-1 (and 0 for 0)
    let x2 = sq(&x);
    let x3 = mul(&x2, &x);
    let x6 = sq(&x3);
    let x12 = sq(&x6);
    let x15 = mul(&x12, &x3);
    let x240 = sq(&sq(&sq(&sq(&x15))));
    let x252 = mul(&x240, &x12);
    let inv = mul(&x252, &x2);
    // the affine map: s_i = b_i ^ b_(i+4) ^ b_(i+5) ^ b_(i+6) ^ b_(i+7) ^ (0x63 bit i)
    let mut s = [0u64; 8];
    for i in 0..8 {
        s[i] = inv[i] ^ inv[(i + 4) % 8] ^ inv[(i + 5) % 8] ^ inv[(i + 6) % 8] ^ inv[(i + 7) % 8];
        if (0x63 >> i) & 1 == 1 {
            s[i] = !s[i];
        }
    }
    for (j, v) in b.iter_mut().enumerate() {
        let mut r = 0u8;
        for (i, p) in s.iter().enumerate() {
            r |= (((p >> j) & 1) as u8) << i;
        }
        *v = r;
    }
}

/// The 15 round keys of AES-256 (FIPS 197 5.2).
pub fn expand_key(key: &[u8; 32]) -> [[u8; 16]; 15] {
    let mut w = [[0u8; 4]; 60];
    for i in 0..8 {
        w[i].copy_from_slice(&key[4 * i..4 * i + 4]);
    }
    let rcon = [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40];
    for i in 8..60 {
        let mut t = w[i - 1];
        if i % 8 == 0 {
            t = [t[1], t[2], t[3], t[0]];
            sub_bytes(&mut t);
            t[0] ^= rcon[i / 8 - 1];
        } else if i % 8 == 4 {
            sub_bytes(&mut t);
        }
        for k in 0..4 {
            w[i][k] = w[i - 8][k] ^ t[k];
        }
    }
    let mut rk = [[0u8; 16]; 15];
    for r in 0..15 {
        for c in 0..4 {
            rk[r][4 * c..4 * c + 4].copy_from_slice(&w[4 * r + c]);
        }
    }
    rk
}

fn xtime(x: u8) -> u8 {
    (x << 1) ^ (0x1b & 0u8.wrapping_sub(x >> 7))
}

/// AES-256 of up to four blocks in place, in software.
fn encrypt_soft(rk: &[[u8; 16]; 15], blocks: &mut [[u8; 16]]) {
    let n = blocks.len();
    debug_assert!(n <= 4);
    let mut buf = [0u8; 64];
    for (b, block) in blocks.iter_mut().enumerate() {
        for i in 0..16 {
            block[i] ^= rk[0][i];
        }
        buf[16 * b..16 * b + 16].copy_from_slice(block);
    }
    for round in 1..15 {
        sub_bytes(&mut buf[..16 * n]);
        for b in 0..n {
            let s: [u8; 16] = buf[16 * b..16 * b + 16].try_into().unwrap();
            let mut t = [0u8; 16];
            for c in 0..4 {
                for r in 0..4 {
                    t[r + 4 * c] = s[r + 4 * ((c + r) % 4)];
                }
            }
            if round != 14 {
                for c in 0..4 {
                    let a = [t[4 * c], t[4 * c + 1], t[4 * c + 2], t[4 * c + 3]];
                    let all = a[0] ^ a[1] ^ a[2] ^ a[3];
                    for r in 0..4 {
                        t[4 * c + r] = a[r] ^ all ^ xtime(a[r] ^ a[(r + 1) % 4]);
                    }
                }
            }
            for i in 0..16 {
                t[i] ^= rk[round][i];
            }
            buf[16 * b..16 * b + 16].copy_from_slice(&t);
        }
    }
    for (b, block) in blocks.iter_mut().enumerate() {
        block.copy_from_slice(&buf[16 * b..16 * b + 16]);
    }
}

/// x * y in GF(2^128) with GCM's bit order (SP 800-38D algorithm 1), bit by bit with masks.
fn gf128_soft(x: u128, y: u128) -> u128 {
    const R: u128 = 0xe1 << 120;
    let (mut z, mut v) = (0u128, y);
    for i in 0..128 {
        let bit = (x >> (127 - i)) & 1;
        z ^= v & 0u128.wrapping_sub(bit);
        let lsb = v & 1;
        v = (v >> 1) ^ (R & 0u128.wrapping_sub(lsb));
    }
    z
}

/// Does this chip have the instructions for the fast, constant-time AES-GCM?
pub fn has_aes_hw() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("aes") && std::is_x86_feature_detected!("pclmulqdq")
            && std::is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
mod hw {
    use std::arch::x86_64::*;

    #[target_feature(enable = "aes,sse2")]
    pub unsafe fn encrypt4(rk: &[[u8; 16]; 15], blocks: &mut [[u8; 16]]) {
        let k: [__m128i; 15] = std::array::from_fn(|i| _mm_loadu_si128(rk[i].as_ptr() as *const __m128i));
        for block in blocks.iter_mut() {
            let mut s = _mm_xor_si128(_mm_loadu_si128(block.as_ptr() as *const __m128i), k[0]);
            for r in 1..14 {
                s = _mm_aesenc_si128(s, k[r]);
            }
            s = _mm_aesenclast_si128(s, k[14]);
            _mm_storeu_si128(block.as_mut_ptr() as *mut __m128i, s);
        }
    }

    /// data ^= the AES-256 counter-mode key stream: counter blocks are the nonce and a
    /// 32-bit big-endian count from `first` on; eight blocks are in flight at once.
    #[target_feature(enable = "aes,sse2,ssse3")]
    pub unsafe fn ctr(rk: &[[u8; 16]; 15], nonce: &[u8; 12], first: u32, data: &mut [u8]) {
        let k: [__m128i; 15] = std::array::from_fn(|i| _mm_loadu_si128(rk[i].as_ptr() as *const __m128i));
        let mut base = [0u8; 16];
        base[..12].copy_from_slice(nonce);
        let base = _mm_loadu_si128(base.as_ptr() as *const __m128i);
        // the count sits in the last four bytes, big-endian: add in little-endian lanes
        let swap = _mm_set_epi8(12, 13, 14, 15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        let mut count = first;
        let mut chunks = data.chunks_exact_mut(128);
        for chunk in &mut chunks {
            let mut s = [_mm_setzero_si128(); 8];
            for (b, x) in s.iter_mut().enumerate() {
                let c = _mm_set_epi32(count.wrapping_add(b as u32) as i32, 0, 0, 0);
                *x = _mm_xor_si128(_mm_or_si128(base, _mm_shuffle_epi8(c, swap)), k[0]);
            }
            count = count.wrapping_add(8);
            for r in 1..14 {
                for x in s.iter_mut() {
                    *x = _mm_aesenc_si128(*x, k[r]);
                }
            }
            for (b, x) in s.iter().enumerate() {
                let ks = _mm_aesenclast_si128(*x, k[14]);
                let p = chunk.as_mut_ptr().add(16 * b) as *mut __m128i;
                _mm_storeu_si128(p, _mm_xor_si128(_mm_loadu_si128(p), ks));
            }
        }
        let rest = chunks.into_remainder();
        for piece in rest.chunks_mut(16) {
            let c = _mm_set_epi32(count as i32, 0, 0, 0);
            let mut x = _mm_xor_si128(_mm_or_si128(base, _mm_shuffle_epi8(c, swap)), k[0]);
            count = count.wrapping_add(1);
            for r in 1..14 {
                x = _mm_aesenc_si128(x, k[r]);
            }
            let mut ks = [0u8; 16];
            _mm_storeu_si128(ks.as_mut_ptr() as *mut __m128i, _mm_aesenclast_si128(x, k[14]));
            for (d, k) in piece.iter_mut().zip(ks.iter()) {
                *d ^= k;
            }
        }
    }

    /// GHASH of whole 16-byte blocks with PCLMULQDQ: y = (y ^ block) * h for each.
    /// Blocks are byte-reversed first so that the carry-less product, shifted left by
    /// one, is GCM's reflected product; then reduced modulo x^128 + x^7 + x^2 + x + 1
    /// (the method of Intel's GCM white paper by Gueron and Kounavis).
    #[target_feature(enable = "pclmulqdq,sse2,ssse3")]
    pub unsafe fn ghash(h: &[u8; 16], y: &mut [u8; 16], data: &[u8]) {
        let rev = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let hh = _mm_shuffle_epi8(_mm_loadu_si128(h.as_ptr() as *const __m128i), rev);
        let mut x = _mm_shuffle_epi8(_mm_loadu_si128(y.as_ptr() as *const __m128i), rev);
        for block in data.chunks_exact(16) {
            let b = _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr() as *const __m128i), rev);
            x = gfmul(_mm_xor_si128(x, b), hh);
        }
        _mm_storeu_si128(y.as_mut_ptr() as *mut __m128i, _mm_shuffle_epi8(x, rev));
    }

    #[target_feature(enable = "pclmulqdq,sse2")]
    unsafe fn gfmul(a: __m128i, b: __m128i) -> __m128i {
        let mut t3 = _mm_clmulepi64_si128(a, b, 0x00);
        let mut t4 = _mm_clmulepi64_si128(a, b, 0x10);
        let mut t5 = _mm_clmulepi64_si128(a, b, 0x01);
        let mut t6 = _mm_clmulepi64_si128(a, b, 0x11);
        t4 = _mm_xor_si128(t4, t5);
        t5 = _mm_slli_si128(t4, 8);
        t4 = _mm_srli_si128(t4, 8);
        t3 = _mm_xor_si128(t3, t5);
        t6 = _mm_xor_si128(t6, t4);
        // shift the 256-bit product left by one bit
        let mut t7 = _mm_srli_epi32(t3, 31);
        let mut t8 = _mm_srli_epi32(t6, 31);
        t3 = _mm_slli_epi32(t3, 1);
        t6 = _mm_slli_epi32(t6, 1);
        let mut t9 = _mm_srli_si128(t7, 12);
        t8 = _mm_slli_si128(t8, 4);
        t7 = _mm_slli_si128(t7, 4);
        t3 = _mm_or_si128(t3, t7);
        t6 = _mm_or_si128(t6, t8);
        t6 = _mm_or_si128(t6, t9);
        // reduce
        t7 = _mm_slli_epi32(t3, 31);
        t8 = _mm_slli_epi32(t3, 30);
        t9 = _mm_slli_epi32(t3, 25);
        t7 = _mm_xor_si128(t7, t8);
        t7 = _mm_xor_si128(t7, t9);
        t8 = _mm_srli_si128(t7, 4);
        t7 = _mm_slli_si128(t7, 12);
        t3 = _mm_xor_si128(t3, t7);
        let mut t2 = _mm_srli_epi32(t3, 1);
        t4 = _mm_srli_epi32(t3, 2);
        t5 = _mm_srli_epi32(t3, 7);
        t2 = _mm_xor_si128(t2, t4);
        t2 = _mm_xor_si128(t2, t5);
        t2 = _mm_xor_si128(t2, t8);
        t3 = _mm_xor_si128(t3, t2);
        _mm_xor_si128(t6, t3)
    }
}

/// AES-256-GCM with the instructions (when `hw`) or in software.
struct Gcm {
    rk: [[u8; 16]; 15],
    h: [u8; 16],
    hw: bool,
}

impl Gcm {
    fn new(key: &[u8; 32], hw: bool) -> Gcm {
        let rk = expand_key(key);
        let mut g = Gcm { rk, h: [0; 16], hw };
        let mut z = [[0u8; 16]];
        g.encrypt(&mut z);
        g.h = z[0];
        g
    }

    fn encrypt(&self, blocks: &mut [[u8; 16]]) {
        #[cfg(target_arch = "x86_64")]
        if self.hw {
            unsafe { hw::encrypt4(&self.rk, blocks) };
            return;
        }
        encrypt_soft(&self.rk, blocks)
    }

    /// GHASH over data padded with zeros to whole blocks.
    fn ghash(&self, y: &mut [u8; 16], data: &[u8]) {
        let whole = data.len() / 16 * 16;
        let mut last = [0u8; 16];
        last[..data.len() - whole].copy_from_slice(&data[whole..]);
        let tail: &[u8] = if whole == data.len() { &[] } else { &last };
        #[cfg(target_arch = "x86_64")]
        if self.hw {
            unsafe {
                hw::ghash(&self.h, y, &data[..whole]);
                hw::ghash(&self.h, y, tail);
            }
            return;
        }
        let h = u128::from_be_bytes(self.h);
        let mut x = u128::from_be_bytes(*y);
        for block in data[..whole].chunks_exact(16).chain(tail.chunks_exact(16)) {
            x = gf128_soft(x ^ u128::from_be_bytes(block.try_into().unwrap()), h);
        }
        *y = x.to_be_bytes();
    }

    /// data ^= the key stream from counter block J0 + 1 on.
    fn ctr(&self, nonce: &[u8; 12], data: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if self.hw {
            unsafe { hw::ctr(&self.rk, nonce, 2, data) };
            return;
        }
        let mut counter = 2u32;
        for chunk in data.chunks_mut(64) {
            let n = (chunk.len() + 15) / 16;
            let mut blocks = [[0u8; 16]; 4];
            for b in blocks.iter_mut().take(n) {
                b[..12].copy_from_slice(nonce);
                b[12..].copy_from_slice(&counter.to_be_bytes());
                counter = counter.wrapping_add(1);
            }
            self.encrypt(&mut blocks[..n]);
            for (i, x) in chunk.iter_mut().enumerate() {
                *x ^= blocks[i / 16][i % 16];
            }
        }
    }

    fn tag(&self, nonce: &[u8; 12], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut y = [0u8; 16];
        self.ghash(&mut y, aad);
        self.ghash(&mut y, ct);
        let mut lens = [0u8; 16];
        lens[..8].copy_from_slice(&(aad.len() as u64 * 8).to_be_bytes());
        lens[8..].copy_from_slice(&(ct.len() as u64 * 8).to_be_bytes());
        self.ghash(&mut y, &lens);
        let mut j0 = [[0u8; 16]];
        j0[0][..12].copy_from_slice(nonce);
        j0[0][15] = 1;
        self.encrypt(&mut j0);
        for i in 0..16 {
            y[i] ^= j0[0][i];
        }
        y
    }
}

/// AES-256-GCM with a 96-bit nonce: the ciphertext followed by the 16-byte tag. `hw`
/// asks for the AES and PCLMULQDQ instructions; it is ignored where the chip lacks them.
pub fn gcm_seal(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], plain: &[u8], hw: bool) -> Vec<u8> {
    let g = Gcm::new(key, hw && has_aes_hw());
    let mut out = plain.to_vec();
    g.ctr(nonce, &mut out);
    let tag = g.tag(nonce, aad, &out);
    out.extend_from_slice(&tag);
    out
}

pub fn gcm_open(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], sealed: &[u8], hw: bool) -> Option<Vec<u8>> {
    if sealed.len() < 16 {
        return None;
    }
    let g = Gcm::new(key, hw && has_aes_hw());
    let (ct, tag) = sealed.split_at(sealed.len() - 16);
    if !same(&g.tag(nonce, aad, ct), tag) {
        return None;
    }
    let mut out = ct.to_vec();
    g.ctr(nonce, &mut out);
    Some(out)
}

// ------------------------------------------------------------------ sealed files

pub const MAGIC: &[u8; 7] = b"NNSEAL\x01";
pub const AES_GCM: u8 = 1;
pub const CHACHA: u8 = 2;
const HEADER: usize = 8 + 12;

/// Which cipher seals a new file: AES-256-GCM on chips with AES instructions,
/// ChaCha20-Poly1305 on the others (the Lotus rule); NUNN_SEAL=aes or chacha chooses.
pub fn seal_alg() -> u8 {
    match std::env::var("NUNN_SEAL").as_deref() {
        Ok("aes") => AES_GCM,
        Ok("chacha") => CHACHA,
        _ => {
            if has_aes_hw() {
                AES_GCM
            } else {
                CHACHA
            }
        }
    }
}

pub fn is_sealed(data: &[u8]) -> bool {
    data.len() >= 8 && &data[..7] == MAGIC
}

fn aad(header: &[u8], name: &str) -> Vec<u8> {
    let mut a = header.to_vec();
    a.extend_from_slice(name.as_bytes());
    a
}

/// A sealed file's bytes; `name` is the file's own name (no folders).
pub fn seal(name: &str, key: &[u8; 32], nonce: &[u8; 12], plain: &[u8]) -> Vec<u8> {
    let alg = seal_alg();
    let mut header = MAGIC.to_vec();
    header.push(alg);
    header.extend_from_slice(nonce);
    let a = aad(&header, name);
    let body = if alg == AES_GCM { gcm_seal(key, nonce, &a, plain, true) } else { chacha_seal(key, nonce, &a, plain) };
    header.extend(body);
    header
}

pub enum OpenError {
    NotSealed,
    UnknownCipher,
    Refused,
}

pub fn open(name: &str, key: &[u8; 32], data: &[u8]) -> Result<Vec<u8>, OpenError> {
    if !is_sealed(data) {
        return Err(OpenError::NotSealed);
    }
    if data.len() < HEADER + 16 {
        return Err(OpenError::Refused);
    }
    let nonce: [u8; 12] = data[8..20].try_into().unwrap();
    let a = aad(&data[..HEADER], name);
    let r = match data[7] {
        AES_GCM => gcm_open(key, &nonce, &a, &data[HEADER..], true),
        CHACHA => chacha_open(key, &nonce, &a, &data[HEADER..]),
        _ => return Err(OpenError::UnknownCipher),
    };
    r.ok_or(OpenError::Refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn aes256_fips197() {
        // FIPS 197 appendix C.3
        let key: [u8; 32] = hex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f").try_into().unwrap();
        let rk = expand_key(&key);
        for hw in [false, true] {
            let mut b = [hex("00112233445566778899aabbccddeeff").try_into().unwrap()];
            let g = Gcm { rk, h: [0; 16], hw: hw && has_aes_hw() };
            g.encrypt(&mut b);
            assert_eq!(b[0].to_vec(), hex("8ea2b7ca516745bfeafc49904b496089"));
        }
    }

    #[test]
    fn gcm_spec_cases() {
        // The GCM specification's test cases 14, 15 and 16 (AES-256)
        let k15 = "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308";
        let p = "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255";
        let cases = [
            ("0000000000000000000000000000000000000000000000000000000000000000", "000000000000000000000000",
             "00000000000000000000000000000000", "", "cea7403d4d606b6e074ec5d3baf39d18", "d0d1c8a799996bf0265b98b5d48ab919"),
            (k15, "cafebabefacedbaddecaf888", p, "",
             "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad",
             "b094dac5d93471bdec1a502270e3cc6c"),
            (k15, "cafebabefacedbaddecaf888", &p[..120], "feedfacedeadbeeffeedfacedeadbeefabaddad2",
             "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",
             "76fc6ece0f4e1768cddf8853bb2d551b"),
        ];
        for (k, n, p, a, c, t) in cases {
            let key: [u8; 32] = hex(k).try_into().unwrap();
            let nonce: [u8; 12] = hex(n).try_into().unwrap();
            for hw in [false, true] {
                let out = gcm_seal(&key, &nonce, &hex(a), &hex(p), hw);
                let mut want = hex(c);
                want.extend(hex(t));
                assert_eq!(out, want, "hw {}", hw);
                assert_eq!(gcm_open(&key, &nonce, &hex(a), &out, hw), Some(hex(p)));
                let mut bad = out.clone();
                bad[0] ^= 1;
                assert_eq!(gcm_open(&key, &nonce, &hex(a), &bad, hw), None);
            }
        }
    }

    #[test]
    fn rfc8439_aead() {
        // RFC 8439 2.8.2
        let key: [u8; 32] = hex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f").try_into().unwrap();
        let nonce: [u8; 12] = hex("070000004041424344454647").try_into().unwrap();
        let aad = hex("50515253c0c1c2c3c4c5c6c7");
        let plain = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let out = chacha_seal(&key, &nonce, &aad, plain);
        let mut want = hex("d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116");
        want.extend(hex("1ae10b594f09e26a7e902ecbd0600691"));
        assert_eq!(out, want);
        assert_eq!(chacha_open(&key, &nonce, &aad, &out).as_deref(), Some(&plain[..]));
    }

    #[test]
    fn rfc8439_poly1305_edges() {
        // RFC 8439 2.5.2 and appendix A.3 vectors 1, 5, 8, 10 and 11
        let k: [u8; 32] = hex("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b").try_into().unwrap();
        assert_eq!(poly1305(&k, b"Cryptographic Forum Research Group").to_vec(), hex("a8061dc1305136c6c22b8baf0c0127a9"));
        assert_eq!(poly1305(&[0; 32], &[0; 64]).to_vec(), vec![0; 16]);
        let mut k6 = [0u8; 32];
        k6[0] = 2;
        assert_eq!(poly1305(&k6, &[0xff; 16]).to_vec(), hex("03000000000000000000000000000000"));
        let k10: [u8; 32] = hex("0100000000000000040000000000000000000000000000000000000000000000").try_into().unwrap();
        let m10 = hex("e33594d7505e43b900000000000000003394d7505e4379cd01000000000000000000000000000000000000000000000001000000000000000000000000000000");
        assert_eq!(poly1305(&k10, &m10).to_vec(), hex("14000000000000005500000000000000"));
        let m11 = hex("e33594d7505e43b900000000000000003394d7505e4379cd010000000000000000000000000000000000000000000000");
        assert_eq!(poly1305(&k10, &m11).to_vec(), hex("13000000000000000000000000000000"));
        let mut k8 = [0u8; 32];
        k8[0] = 1;
        let m8 = hex("fffffffffffffffffffffffffffffffffbfefefefefefefefefefefefefefefe01010101010101010101010101010101");
        assert_eq!(poly1305(&k8, &m8).to_vec(), vec![0; 16]);
    }

    #[test]
    fn hw_and_soft_agree() {
        let mut x = 0x1234_5678u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0xff) as u8
        };
        for len in [0usize, 1, 15, 16, 17, 63, 64, 65, 200, 1000] {
            let key: [u8; 32] = std::array::from_fn(|_| next());
            let nonce: [u8; 12] = std::array::from_fn(|_| next());
            let aad: Vec<u8> = (0..len % 37).map(|_| next()).collect();
            let p: Vec<u8> = (0..len).map(|_| next()).collect();
            assert_eq!(gcm_seal(&key, &nonce, &aad, &p, false), gcm_seal(&key, &nonce, &aad, &p, true));
        }
    }

    #[test]
    fn sealed_files() {
        let key = [7u8; 32];
        let nonce = [9u8; 12];
        let s = seal("page-1.txt", &key, &nonce, b"hello");
        assert!(is_sealed(&s));
        assert_eq!(open("page-1.txt", &key, &s).ok(), Some(b"hello".to_vec()));
        assert!(matches!(open("page-2.txt", &key, &s), Err(OpenError::Refused)));
        assert!(matches!(open("page-1.txt", &[8u8; 32], &s), Err(OpenError::Refused)));
        assert!(matches!(open("page-1.txt", &key, b"hello"), Err(OpenError::NotSealed)));
    }
}

#[cfg(test)]
mod speed {
    #[test]
    #[ignore]
    fn speed() {
        let data = vec![5u8; 64 << 20];
        let key = [1u8; 32];
        let nonce = [2u8; 12];
        let t = std::time::Instant::now();
        let g = super::Gcm::new(&key, true);
        let mut d = data.clone();
        g.ctr(&nonce, &mut d);
        let a = t.elapsed();
        let t = std::time::Instant::now();
        let mut y = [0u8; 16];
        g.ghash(&mut y, &d);
        let b = t.elapsed();
        let t = std::time::Instant::now();
        let _ = super::chacha_seal(&key, &nonce, &[], &data);
        let c = t.elapsed();
        let t = std::time::Instant::now();
        let g = super::Gcm::new(&key, false);
        let mut d = data[..1 << 20].to_vec();
        g.ctr(&nonce, &mut d);
        let mut y = [0u8; 16];
        g.ghash(&mut y, &d);
        let e = t.elapsed();
        eprintln!("64 MiB: ctr {:?} ghash {:?} chacha20-poly1305 {:?}; software AES-GCM 1 MiB {:?}", a, b, c, e);
    }
}
