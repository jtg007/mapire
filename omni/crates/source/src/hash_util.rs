//! Pure-Rust FIPS 180-4 SHA-256 and BLAKE3 hex digest helpers (zero new crates, zero `unsafe`).

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const B3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];
const B3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const B3_CHUNK_START: u32 = 1 << 0;
const B3_CHUNK_END: u32 = 1 << 1;
const B3_PARENT: u32 = 1 << 2;
const B3_ROOT: u32 = 1 << 3;
const B3_BLOCK_LEN: usize = 64;
const B3_CHUNK_LEN: usize = 1024;

/// Compute lowercase 64-char FIPS 180-4 SHA-256 hex digest.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let mut state = SHA_H0;
    let total_bits = (data.len() as u64).wrapping_mul(8);
    let mut offset = 0usize;
    while data.len() - offset >= 64 {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(&data[offset..offset + 64]);
        sha_compress(&mut state, &blk);
        offset += 64;
    }
    let rem = &data[offset..];
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() + 1 > 56 {
        sha_compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&total_bits.to_be_bytes());
    sha_compress(&mut state, &tail);
    words_be_to_hex(&state)
}

fn sha_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, slot) in w.iter_mut().enumerate().take(16) {
        let j = i * 4;
        *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (dst, add) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *dst = dst.wrapping_add(add);
    }
}

/// Compute lowercase 64-char BLAKE3 hex digest (standard reference spec, arbitrary input length).
pub(crate) fn blake3_hex(input: &[u8]) -> String {
    let mut cv_stack: Vec<[u32; 8]> = Vec::new();
    let mut total_chunks: u64 = 0;
    let mut pos = 0usize;

    while pos < input.len() || (pos == 0 && input.is_empty()) {
        let remaining = input.len() - pos;
        let is_last = remaining <= B3_CHUNK_LEN;
        let take = remaining.min(B3_CHUNK_LEN);
        let chunk = &input[pos..pos + take];
        pos += take;

        let out = b3_chunk_output(chunk, total_chunks);
        if is_last {
            let mut cur = out;
            while let Some(left) = cv_stack.pop() {
                cur = b3_parent_output(&left, &cur.cv());
            }
            return words_le_to_hex(&cur.root_cv());
        }
        let mut new_cv = out.cv();
        total_chunks += 1;
        let mut merge = total_chunks;
        while (merge & 1) == 0 {
            let left = cv_stack.pop().expect("balanced BLAKE3 tree stack");
            new_cv = b3_parent_output(&left, &new_cv).cv();
            merge >>= 1;
        }
        cv_stack.push(new_cv);
    }
    words_le_to_hex(&B3_IV)
}

struct B3Output {
    cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl B3Output {
    fn cv(&self) -> [u32; 8] {
        let out = b3_compress(
            &self.cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        );
        [
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
        ]
    }

    fn root_cv(&self) -> [u32; 8] {
        let out = b3_compress(
            &self.cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags | B3_ROOT,
        );
        [
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
        ]
    }
}

fn b3_chunk_output(chunk: &[u8], chunk_counter: u64) -> B3Output {
    let mut cv = B3_IV;
    let mut offset = 0usize;
    let mut first = true;
    loop {
        let rem = chunk.len() - offset;
        let is_last = rem <= B3_BLOCK_LEN;
        let take = rem.min(B3_BLOCK_LEN);
        let mut block = [0u8; B3_BLOCK_LEN];
        block[..take].copy_from_slice(&chunk[offset..offset + take]);
        let words = block_to_le_words(&block);
        let mut flags = 0u32;
        if first {
            flags |= B3_CHUNK_START;
        }
        if is_last {
            flags |= B3_CHUNK_END;
            return B3Output {
                cv,
                block_words: words,
                counter: chunk_counter,
                block_len: take as u32,
                flags,
            };
        }
        let full = b3_compress(&cv, &words, chunk_counter, B3_BLOCK_LEN as u32, flags);
        cv = [
            full[0], full[1], full[2], full[3], full[4], full[5], full[6], full[7],
        ];
        offset += B3_BLOCK_LEN;
        first = false;
    }
}

fn b3_parent_output(left: &[u32; 8], right: &[u32; 8]) -> B3Output {
    let mut words = [0u32; 16];
    words[..8].copy_from_slice(left);
    words[8..].copy_from_slice(right);
    B3Output {
        cv: B3_IV,
        block_words: words,
        counter: 0,
        block_len: B3_BLOCK_LEN as u32,
        flags: B3_PARENT,
    }
}

fn b3_g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

fn b3_round(s: &mut [u32; 16], m: &[u32; 16]) {
    b3_g(s, 0, 4, 8, 12, m[0], m[1]);
    b3_g(s, 1, 5, 9, 13, m[2], m[3]);
    b3_g(s, 2, 6, 10, 14, m[4], m[5]);
    b3_g(s, 3, 7, 11, 15, m[6], m[7]);
    b3_g(s, 0, 5, 10, 15, m[8], m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7, 8, 13, m[12], m[13]);
    b3_g(s, 3, 4, 9, 14, m[14], m[15]);
}

fn b3_compress(
    cv: &[u32; 8],
    m_in: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut s = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        B3_IV[0],
        B3_IV[1],
        B3_IV[2],
        B3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *m_in;
    for r in 0..7 {
        b3_round(&mut s, &m);
        if r < 6 {
            let mut next = [0u32; 16];
            for (i, &p) in B3_MSG_PERM.iter().enumerate() {
                next[i] = m[p];
            }
            m = next;
        }
    }
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

fn block_to_le_words(block: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        let j = i * 4;
        *slot = u32::from_le_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    out
}

fn words_be_to_hex(words: &[u32; 8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for w in words {
        for b in w.to_be_bytes() {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

fn words_le_to_hex(words: &[u32; 8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for w in words {
        for b in w.to_le_bytes() {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_sha256_and_blake3_official_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            blake3_hex(b""),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            blake3_hex(b"abc"),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        let multi: Vec<u8> = (0..1025u32).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            blake3_hex(&multi),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
    }
}
