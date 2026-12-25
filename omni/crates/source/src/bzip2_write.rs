//! Pure-Rust BZip2 compressor (`BZh1`..`BZh9`, default `BZh1` 100 KB blocks).
//!
//! Produces standard bzip2 bitstreams compatible with GNU `bzip2`, Python `bz2`,
//! and Source Engine FastDL HTTP clients. Zero `unsafe`, zero external crates.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs;
use std::io;
use std::path::Path;

use crate::bsp_autopak_scan::atomic_write_bytes;

const DEFAULT_LEVEL: u8 = 1;
const BLOCK_HEADER_MAGIC: u64 = 0x3141_5926_5359;
const STREAM_FOOTER_MAGIC: u64 = 0x1772_4538_5090;
const BZIP2_CRC_POLY: u32 = 0x04C1_1DB7;
const MAX_CODE_BITS: u32 = 20;
const GROUP_SIZE: usize = 50;
const REFINE_ITERS: usize = 4;
const MAX_GROUPS: usize = 6;
const MAX_ALPHA_SIZE: usize = 258;
const RLE_HEADROOM: usize = 100;
const MAX_RLE_RUN: usize = 259;

const CRC32_TABLE: [u32; 256] = build_crc32_table();

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ BZIP2_CRC_POLY;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

#[inline]
fn crc32_update(mut crc: u32, byte: u8) -> u32 {
    crc = (crc << 8) ^ CRC32_TABLE[((crc >> 24) as u8 ^ byte) as usize];
    crc
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u8,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u32, count: u8) {
        if count == 0 {
            return;
        }
        let mask = if count == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << count) - 1
        };
        self.buf = (self.buf << count) | (u64::from(value) & mask);
        self.bits += count;
        while self.bits >= 8 {
            self.bits -= 8;
            self.out.push((self.buf >> self.bits) as u8);
        }
        self.buf &= (1u64 << self.bits) - 1;
    }

    #[inline]
    fn write_u48(&mut self, value: u64) {
        self.write_bits((value >> 24) as u32, 24);
        self.write_bits((value & 0x00FF_FFFF) as u32, 24);
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        if self.bits == 0 {
            self.out.extend_from_slice(bytes);
        } else {
            for &b in bytes {
                self.write_bits(u32::from(b), 8);
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf << (8 - self.bits)) as u8);
            self.bits = 0;
        }
        self.out
    }
}

/// Encode `data` into a standard `BZh1` bzip2 stream (100 KB blocks).
pub fn encode_bzip2(data: &[u8]) -> Vec<u8> {
    encode_bzip2_level(data, DEFAULT_LEVEL)
}

/// Encode `data` into a standard `BZh1`..`BZh9` bzip2 stream.
pub fn encode_bzip2_level(data: &[u8], level: u8) -> Vec<u8> {
    let clamped = level.clamp(1, 9);
    let max_block = usize::from(clamped) * 100_000 - RLE_HEADROOM;
    let mut bw = BitWriter::with_capacity(data.len().min(64 * 1024) + 64);
    bw.write_bytes(&[b'B', b'Z', b'h', b'0' + clamped]);

    let mut combined_crc = 0u32;
    let mut pos = 0usize;
    while pos < data.len() {
        let (rle, block_crc, consumed) = encode_rle1_block(&data[pos..], max_block);
        pos += consumed;
        combined_crc = combined_crc.rotate_left(1) ^ block_crc;
        write_block(&mut bw, &rle, block_crc);
    }

    bw.write_u48(STREAM_FOOTER_MAGIC);
    bw.write_bits(combined_crc, 32);
    bw.finish()
}

/// Read `src`, compress with [`encode_bzip2`], atomically write `dst`, and return byte length.
pub fn compress_file_to_bz2(src: &Path, dst: &Path) -> Result<u64, io::Error> {
    let raw = fs::read(src)?;
    let compressed = encode_bzip2(&raw);
    if let Some(parent) = dst.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    atomic_write_bytes(dst, &compressed)
        .map_err(|err| io::Error::other(format!("failed writing `{}`: {err}", dst.display())))?;
    Ok(compressed.len() as u64)
}

fn encode_rle1_block(input: &[u8], max_rle_len: usize) -> (Vec<u8>, u32, usize) {
    let mut rle = Vec::with_capacity(input.len().min(max_rle_len));
    let mut crc = u32::MAX;
    let mut i = 0usize;

    while i < input.len() && rle.len() + 5 <= max_rle_len {
        let byte = input[i];
        let mut run = 1usize;
        while i + run < input.len() && input[i + run] == byte && run < MAX_RLE_RUN {
            run += 1;
        }
        for _ in 0..run {
            crc = crc32_update(crc, byte);
        }
        if run <= 3 {
            for _ in 0..run {
                rle.push(byte);
            }
        } else {
            rle.extend_from_slice(&[byte, byte, byte, byte, (run - 4) as u8]);
        }
        i += run;
    }
    (rle, !crc, i)
}

fn bwt_transform(data: &[u8]) -> (Vec<u8>, u32) {
    let n = data.len();
    if n <= 1 {
        return (data.to_vec(), 0);
    }

    let mut rank: Vec<usize> = data.iter().map(|&b| usize::from(b)).collect();
    let mut max_rank = 256usize;
    let mut sa = counting_sort_init(n, &rank, max_rank);
    let mut sa_tmp = vec![0usize; n];
    let mut new_rank = vec![0usize; n];
    let mut counts = vec![0usize; n.max(256)];

    let mut all_equal = true;
    for &b in &data[1..] {
        if b != data[0] {
            all_equal = false;
            break;
        }
    }
    if all_equal {
        return (data.to_vec(), 0);
    }

    let mut k = 1usize;
    while k < n {
        let shift = k % n;
        for (idx, &s) in sa.iter().enumerate() {
            sa_tmp[idx] = if s >= shift { s - shift } else { s + n - shift };
        }
        counts[..max_rank].fill(0);
        for &s in &sa_tmp {
            counts[rank[s]] += 1;
        }
        let mut sum = 0usize;
        for c in &mut counts[..max_rank] {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &s in &sa_tmp {
            let r = rank[s];
            sa[counts[r]] = s;
            counts[r] += 1;
        }

        new_rank[sa[0]] = 0;
        let mut classes = 1usize;
        for i in 1..n {
            let prev = sa[i - 1];
            let curr = sa[i];
            let prev2 = if prev + k < n {
                rank[prev + k]
            } else {
                rank[prev + k - n]
            };
            let curr2 = if curr + k < n {
                rank[curr + k]
            } else {
                rank[curr + k - n]
            };
            if rank[prev] != rank[curr] || prev2 != curr2 {
                classes += 1;
            }
            new_rank[curr] = classes - 1;
        }
        std::mem::swap(&mut rank, &mut new_rank);
        max_rank = classes;
        if classes == n {
            break;
        }
        k <<= 1;
    }

    let mut last = Vec::with_capacity(n);
    let mut orig_ptr = 0u32;
    for (i, &s) in sa.iter().enumerate() {
        if s == 0 {
            orig_ptr = i as u32;
            last.push(data[n - 1]);
        } else {
            last.push(data[s - 1]);
        }
    }
    (last, orig_ptr)
}

fn counting_sort_init(n: usize, rank: &[usize], max_rank: usize) -> Vec<usize> {
    let mut counts = vec![0usize; max_rank];
    for &r in rank {
        counts[r] += 1;
    }
    let mut sum = 0usize;
    for c in &mut counts {
        let v = *c;
        *c = sum;
        sum += v;
    }
    let mut sa = vec![0usize; n];
    for (i, &r) in rank.iter().enumerate() {
        sa[counts[r]] = i;
        counts[r] += 1;
    }
    sa
}

fn mtf_and_rle2(bwt: &[u8]) -> ([bool; 256], Vec<u16>, usize) {
    let mut in_use = [false; 256];
    for &b in bwt {
        in_use[usize::from(b)] = true;
    }
    let mut unseq_to_seq = [0u8; 256];
    let mut n_in_use = 0usize;
    for b in 0..256 {
        if in_use[b] {
            unseq_to_seq[b] = n_in_use as u8;
            n_in_use += 1;
        }
    }
    let eob = (n_in_use + 1) as u16;
    let alpha_size = n_in_use + 2;
    let mut yy: Vec<u8> = (0..n_in_use).map(|i| i as u8).collect();
    let mut mtf = Vec::with_capacity(bwt.len() + 16);
    let mut zpend = 0usize;

    let flush_zeros = |zpend: &mut usize, out: &mut Vec<u16>| {
        if *zpend == 0 {
            return;
        }
        let mut z = *zpend - 1;
        loop {
            out.push(if (z & 1) == 0 { 0 } else { 1 });
            if z < 2 {
                break;
            }
            z = (z - 2) / 2;
        }
        *zpend = 0;
    };

    for &raw in bwt {
        let sym = unseq_to_seq[usize::from(raw)];
        if yy[0] == sym {
            zpend += 1;
        } else {
            flush_zeros(&mut zpend, &mut mtf);
            let mut pos = 1usize;
            while yy[pos] != sym {
                pos += 1;
            }
            yy.copy_within(0..pos, 1);
            yy[0] = sym;
            mtf.push((pos + 1) as u16);
        }
    }
    flush_zeros(&mut zpend, &mut mtf);
    mtf.push(eob);
    (in_use, mtf, alpha_size)
}

fn write_block(bw: &mut BitWriter, rle: &[u8], block_crc: u32) {
    let (bwt, orig_ptr) = bwt_transform(rle);
    let (in_use, mtf, alpha_size) = mtf_and_rle2(&bwt);

    bw.write_u48(BLOCK_HEADER_MAGIC);
    bw.write_bits(block_crc, 32);
    bw.write_bits(0, 1); // randomized = false
    bw.write_bits(orig_ptr, 24);

    // Used-symbol bitmap.
    let mut used_groups = [false; 16];
    for g in 0..16 {
        used_groups[g] = in_use[g * 16..(g + 1) * 16].iter().any(|&v| v);
        bw.write_bits(u32::from(used_groups[g]), 1);
    }
    for (g, &is_used) in used_groups.iter().enumerate() {
        if is_used {
            for b in &in_use[g * 16..(g + 1) * 16] {
                bw.write_bits(u32::from(*b), 1);
            }
        }
    }

    let n_groups = choose_n_groups(mtf.len());
    let (selectors, lengths) = build_huffman_tables(&mtf, alpha_size, n_groups);
    let n_selectors = selectors.len();

    bw.write_bits(n_groups as u32, 3);
    bw.write_bits(n_selectors as u32, 15);

    // MTF-encode selector list.
    let mut pos: [u8; MAX_GROUPS] = [0, 1, 2, 3, 4, 5];
    for &sel in &selectors {
        let mut idx = 0usize;
        while pos[idx] != sel {
            idx += 1;
        }
        pos.copy_within(0..idx, 1);
        pos[0] = sel;
        for _ in 0..idx {
            bw.write_bits(1, 1);
        }
        bw.write_bits(0, 1);
    }

    // Delta-encoded Huffman code bit lengths.
    for table in &lengths {
        let mut curr = i32::from(table[0]);
        bw.write_bits(curr as u32, 5);
        for &target_u8 in table {
            let target = i32::from(target_u8);
            while curr < target {
                bw.write_bits(0b10, 2);
                curr += 1;
            }
            while curr > target {
                bw.write_bits(0b11, 2);
                curr -= 1;
            }
            bw.write_bits(0, 1);
        }
    }

    // Canonical Huffman codes and symbol stream.
    let codes: Vec<Vec<u32>> = lengths.iter().map(|l| canonical_codes(l)).collect();
    for (g_idx, chunk) in mtf.chunks(GROUP_SIZE).enumerate() {
        let t = usize::from(selectors[g_idx]);
        let table_codes = &codes[t];
        let table_lens = &lengths[t];
        for &sym in chunk {
            let s = usize::from(sym);
            bw.write_bits(table_codes[s], table_lens[s]);
        }
    }
}

fn choose_n_groups(mtf_len: usize) -> usize {
    if mtf_len < 200 {
        2
    } else if mtf_len < 600 {
        3
    } else if mtf_len < 1200 {
        4
    } else if mtf_len < 2400 {
        5
    } else {
        6
    }
}

fn build_huffman_tables(
    mtf: &[u16],
    alpha_size: usize,
    n_groups: usize,
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut mtf_freq = [0u32; MAX_ALPHA_SIZE];
    for &s in mtf {
        mtf_freq[usize::from(s)] += 1;
    }

    let mut lengths = vec![vec![15u8; alpha_size]; n_groups];
    let mut rem_freq: u64 = mtf.len() as u64;
    let mut gs = 0usize;
    for (t, table) in lengths.iter_mut().enumerate() {
        let rem_groups = n_groups - t;
        let target = rem_freq / (rem_groups as u64);
        let mut ge = gs;
        let mut sum = 0u64;
        while ge < alpha_size && (sum < target || ge == gs) {
            sum += u64::from(mtf_freq[ge]);
            ge += 1;
        }
        if t + 1 == n_groups {
            ge = alpha_size;
        }
        for sym in &mut table[gs..ge] {
            *sym = 1;
        }
        rem_freq = rem_freq.saturating_sub(sum);
        gs = ge;
    }

    let n_selectors = mtf.len().div_ceil(GROUP_SIZE).max(1);
    let mut selectors = vec![0u8; n_selectors];
    let mut rfreq = vec![vec![0u32; alpha_size]; n_groups];

    for _ in 0..REFINE_ITERS {
        for rf in &mut rfreq {
            rf.fill(0);
        }
        for (g_idx, chunk) in mtf.chunks(GROUP_SIZE).enumerate() {
            let mut best_t = 0usize;
            let mut best_cost = u32::MAX;
            for (t, table) in lengths.iter().enumerate() {
                let mut cost = 0u32;
                for &sym in chunk {
                    cost += u32::from(table[usize::from(sym)]);
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_t = t;
                }
            }
            selectors[g_idx] = best_t as u8;
            for &sym in chunk {
                rfreq[best_t][usize::from(sym)] += 1;
            }
        }
        for t in 0..n_groups {
            lengths[t] = make_code_lengths(&rfreq[t]);
        }
    }

    (selectors, lengths)
}

fn make_code_lengths(freqs: &[u32]) -> Vec<u8> {
    let n = freqs.len();
    let mut weights: Vec<u64> = freqs.iter().map(|&f| u64::from(f.max(1))).collect();
    loop {
        let mut parent = vec![usize::MAX; n * 2];
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::with_capacity(n);
        for (sym, &w) in weights.iter().enumerate() {
            heap.push(Reverse((w, sym)));
        }
        let mut next_node = n;
        while heap.len() > 1 {
            let Reverse((w1, n1)) = heap.pop().expect("len > 1");
            let Reverse((w2, n2)) = heap.pop().expect("len > 1");
            parent[n1] = next_node;
            parent[n2] = next_node;
            heap.push(Reverse((w1 + w2, next_node)));
            next_node += 1;
        }
        let mut lens = vec![0u8; n];
        let mut max_len = 0u32;
        for (sym, slot) in lens.iter_mut().enumerate().take(n) {
            let mut depth = 0u32;
            let mut cur = sym;
            while parent[cur] != usize::MAX {
                depth += 1;
                cur = parent[cur];
            }
            let d = depth.max(1);
            max_len = max_len.max(d);
            *slot = d as u8;
        }
        if max_len <= MAX_CODE_BITS {
            return lens;
        }
        for w in &mut weights {
            *w = 1 + (*w / 2);
        }
    }
}

fn canonical_codes(lengths: &[u8]) -> Vec<u32> {
    let min_len = lengths.iter().copied().min().unwrap_or(1);
    let max_len = lengths.iter().copied().max().unwrap_or(1);
    let mut codes = vec![0u32; lengths.len()];
    let mut code = 0u32;
    for l in min_len..=max_len {
        for (sym, &len) in lengths.iter().enumerate() {
            if len == l {
                codes[sym] = code;
                code += 1;
            }
        }
        code <<= 1;
    }
    codes
}
