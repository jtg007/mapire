//! Pure-Rust non-interlaced PNG + RFC 1950/1951 Inflate grayscale decoder (Paket 5.2).

pub const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

const MAX_PNG_DIM: u32 = 4096;
const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
const MAX_HUFF_BITS: usize = 15;
const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Decoded normalized grayscale height samples (`[0.0..=1.0]`, row-major) from a PNG image.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedPngGray {
    pub width: u32,
    pub height: u32,
    pub samples_norm: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Ihdr {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    channels: usize,
}

/// Decode a standard 8/16-bit Gray, Gray+Alpha, RGB, or RGBA non-interlaced PNG to `[0.0..=1.0]`.
pub fn decode_png_gray(data: &[u8]) -> Result<DecodedPngGray, String> {
    let (ihdr, pixels) = decode_png_pixels(data)?;
    Ok(DecodedPngGray {
        width: ihdr.width,
        height: ihdr.height,
        samples_norm: pixels_to_norm_gray(&pixels, ihdr),
    })
}

/// Decode a standard 8/16-bit Gray, Gray+Alpha, RGB, or RGBA non-interlaced PNG to packed `RGB8`.
pub(crate) fn decode_png_rgb8(data: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let (ihdr, pixels) = decode_png_pixels(data)?;
    let is_rgb = ihdr.color_type == 2 || ihdr.color_type == 6;
    let mut out = Vec::with_capacity(ihdr.width as usize * ihdr.height as usize * 3);
    if ihdr.bit_depth == 8 {
        for px in pixels.chunks_exact(ihdr.channels) {
            if is_rgb {
                out.extend_from_slice(&[px[0], px[1], px[2]]);
            } else {
                out.extend_from_slice(&[px[0], px[0], px[0]]);
            }
        }
    } else {
        for px in pixels.chunks_exact(ihdr.channels * 2) {
            let (r, g, b) = if is_rgb {
                (px[0], px[2], px[4])
            } else {
                (px[0], px[0], px[0])
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    Ok((ihdr.width, ihdr.height, out))
}

fn decode_png_pixels(data: &[u8]) -> Result<(Ihdr, Vec<u8>), String> {
    if data.len() < 8 || &data[0..8] != PNG_SIGNATURE {
        return Err("invalid PNG signature".to_owned());
    }
    let (ihdr, idat) = parse_png_chunks(data)?;
    let bpp = ihdr.channels * (ihdr.bit_depth as usize / 8);
    let row_bytes = (ihdr.width as usize)
        .checked_mul(bpp)
        .ok_or("PNG row overflow")?;
    let stride = row_bytes.checked_add(1).ok_or("PNG stride overflow")?;
    let expected_raw = (ihdr.height as usize)
        .checked_mul(stride)
        .ok_or("PNG size overflow")?;
    if expected_raw > MAX_DECOMPRESSED_BYTES {
        return Err(format!(
            "PNG decoded size {expected_raw} exceeds {MAX_DECOMPRESSED_BYTES} byte limit"
        ));
    }
    let raw = inflate_zlib(&idat, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(format!(
            "PNG IDAT decoded length mismatch: expected {expected_raw}, got {}",
            raw.len()
        ));
    }
    Ok((
        ihdr,
        unfilter_scanlines(&raw, ihdr.height as usize, row_bytes, bpp)?,
    ))
}

fn parse_png_chunks(data: &[u8]) -> Result<(Ihdr, Vec<u8>), String> {
    let mut pos = 8usize;
    let mut ihdr: Option<Ihdr> = None;
    let mut idat = Vec::new();
    let mut saw_iend = false;

    while pos < data.len() {
        let hdr_end = pos.checked_add(8).ok_or("PNG chunk offset overflow")?;
        if hdr_end > data.len() {
            return Err("truncated PNG chunk header".to_owned());
        }
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let body_end = hdr_end
            .checked_add(len)
            .ok_or("PNG chunk length overflow")?;
        let chunk_end = body_end.checked_add(4).ok_or("PNG chunk CRC overflow")?;
        if chunk_end > data.len() {
            return Err("truncated PNG chunk payload".to_owned());
        }
        let body = &data[hdr_end..body_end];
        pos = chunk_end;

        match &kind {
            b"IHDR" => {
                if ihdr.is_some() || len != 13 {
                    return Err("invalid or duplicate PNG IHDR chunk".to_owned());
                }
                ihdr = Some(parse_ihdr(body)?);
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err("PNG IDAT appeared before IHDR".to_owned());
                }
                if idat.len().saturating_add(body.len()) > MAX_DECOMPRESSED_BYTES {
                    return Err("PNG IDAT stream exceeds size limit".to_owned());
                }
                idat.extend_from_slice(body);
            }
            b"IEND" => {
                if len != 0 {
                    return Err("invalid non-empty PNG IEND chunk".to_owned());
                }
                saw_iend = true;
                break;
            }
            _ => {
                if ihdr.is_none() {
                    return Err("first PNG chunk must be IHDR".to_owned());
                }
            }
        }
    }

    let ihdr = ihdr.ok_or_else(|| "missing PNG IHDR chunk".to_owned())?;
    if !saw_iend {
        return Err("missing PNG IEND chunk".to_owned());
    }
    if idat.is_empty() {
        return Err("missing PNG IDAT payload".to_owned());
    }
    Ok((ihdr, idat))
}

fn parse_ihdr(body: &[u8]) -> Result<Ihdr, String> {
    let width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
    let height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
    if width == 0 || height == 0 || width > MAX_PNG_DIM || height > MAX_PNG_DIM {
        return Err(format!(
            "PNG dimensions {width}x{height} out of range 1..={MAX_PNG_DIM}"
        ));
    }
    let bit_depth = body[8];
    let color_type = body[9];
    let compression = body[10];
    let filter = body[11];
    let interlace = body[12];
    if bit_depth != 8 && bit_depth != 16 {
        return Err(format!(
            "unsupported PNG bit depth {bit_depth} (expected 8 or 16)"
        ));
    }
    let channels = match color_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err(format!("unsupported PNG color type {color_type}")),
    };
    if compression != 0 || filter != 0 {
        return Err("unsupported PNG compression or filter method".to_owned());
    }
    if interlace != 0 {
        return Err("interlaced PNGs are not supported".to_owned());
    }
    Ok(Ihdr {
        width,
        height,
        bit_depth,
        color_type,
        channels,
    })
}

fn unfilter_scanlines(
    raw: &[u8],
    height: usize,
    row_bytes: usize,
    bpp: usize,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; height * row_bytes];
    let stride = row_bytes + 1;
    for y in 0..height {
        let src_start = y * stride;
        let filter = raw[src_start];
        let src = &raw[src_start + 1..src_start + stride];
        let dst_start = y * row_bytes;
        let prev_start = dst_start.saturating_sub(row_bytes);
        for x in 0..row_bytes {
            let a = if x >= bpp {
                out[dst_start + x - bpp]
            } else {
                0
            };
            let b = if y > 0 { out[prev_start + x] } else { 0 };
            let c = if y > 0 && x >= bpp {
                out[prev_start + x - bpp]
            } else {
                0
            };
            let recon = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => src[x].wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err(format!("invalid PNG scanline filter {filter} on row {y}")),
            };
            out[dst_start + x] = recon;
        }
    }
    Ok(out)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn pixels_to_norm_gray(pixels: &[u8], ihdr: Ihdr) -> Vec<f32> {
    let count = ihdr.width as usize * ihdr.height as usize;
    let mut out = Vec::with_capacity(count);
    let is_rgb = ihdr.color_type == 2 || ihdr.color_type == 6;
    if ihdr.bit_depth == 8 {
        for px in pixels.chunks_exact(ihdr.channels) {
            let v = if is_rgb {
                (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0
            } else {
                px[0] as f32 / 255.0
            };
            out.push(v.clamp(0.0, 1.0));
        }
    } else {
        let step = ihdr.channels * 2;
        for px in pixels.chunks_exact(step) {
            let v = if is_rgb {
                let r = u16::from_be_bytes([px[0], px[1]]) as f32;
                let g = u16::from_be_bytes([px[2], px[3]]) as f32;
                let b = u16::from_be_bytes([px[4], px[5]]) as f32;
                (0.299 * r + 0.587 * g + 0.114 * b) / 65535.0
            } else {
                u16::from_be_bytes([px[0], px[1]]) as f32 / 65535.0
            };
            out.push(v.clamp(0.0, 1.0));
        }
    }
    out
}

fn inflate_zlib(z: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if z.len() < 6 {
        return Err("zlib stream too short".to_owned());
    }
    let cmf = z[0];
    let flg = z[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return Err("unsupported zlib compression method or window".to_owned());
    }
    if !((cmf as u16) << 8 | flg as u16).is_multiple_of(31) {
        return Err("invalid zlib header checksum".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("zlib preset dictionaries are not supported".to_owned());
    }
    let expected_adler = u32::from_be_bytes([
        z[z.len() - 4],
        z[z.len() - 3],
        z[z.len() - 2],
        z[z.len() - 1],
    ]);
    let out = inflate_deflate(&z[2..z.len() - 4], max_out)?;
    if adler32(&out) != expected_adler {
        return Err("zlib Adler-32 checksum mismatch".to_owned());
    }
    Ok(out)
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    fn read(&mut self, n: u32) -> Result<u32, String> {
        while self.bits < n {
            if self.pos >= self.data.len() {
                return Err("unexpected end of DEFLATE stream".to_owned());
            }
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn read_aligned_bytes(&mut self, count: usize) -> Result<&'a [u8], String> {
        let drop_bits = self.bits % 8;
        self.buf >>= drop_bits;
        self.bits -= drop_bits;
        self.pos -= (self.bits / 8) as usize;
        self.buf = 0;
        self.bits = 0;
        let end = self
            .pos
            .checked_add(count)
            .ok_or_else(|| "DEFLATE stored length overflow".to_owned())?;
        if end > self.data.len() {
            return Err("truncated DEFLATE stored block".to_owned());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
}

struct HuffmanTable {
    counts: [u16; MAX_HUFF_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; MAX_HUFF_BITS + 1];
        for &l in lengths {
            let l = l as usize;
            if l > MAX_HUFF_BITS {
                return Err("Huffman code length exceeds 15 bits".to_owned());
            }
            if l > 0 {
                counts[l] = counts[l]
                    .checked_add(1)
                    .ok_or_else(|| "Huffman table overflow".to_owned())?;
            }
        }
        let mut left = 1i32;
        for &c in &counts[1..] {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err("oversubscribed Huffman tree".to_owned());
            }
        }
        let mut offsets = [0usize; MAX_HUFF_BITS + 1];
        for len in 1..MAX_HUFF_BITS {
            offsets[len + 1] = offsets[len] + counts[len] as usize;
        }
        let total = offsets[MAX_HUFF_BITS] + counts[MAX_HUFF_BITS] as usize;
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let slot = &mut offsets[l as usize];
                symbols[*slot] = sym as u16;
                *slot += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, bits: &mut BitReader<'_>) -> Result<u16, String> {
        if self.symbols.is_empty() {
            return Err("empty Huffman table in DEFLATE stream".to_owned());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=MAX_HUFF_BITS {
            code |= bits.read(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in DEFLATE stream".to_owned())
    }
}

pub(crate) fn inflate_deflate(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut bits = BitReader::new(data);
    let mut out = Vec::with_capacity(max_out.min(64 * 1024));
    loop {
        let bfinal = bits.read(1)?;
        let btype = bits.read(2)?;
        match btype {
            0 => {
                let hdr = bits.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    return Err("invalid DEFLATE stored block length complement".to_owned());
                }
                if out.len().saturating_add(len as usize) > max_out {
                    return Err("DEFLATE output exceeds expected size".to_owned());
                }
                out.extend_from_slice(bits.read_aligned_bytes(len as usize)?);
            }
            1 => {
                let mut lit_lens = [8u8; 288];
                lit_lens[144..256].fill(9);
                lit_lens[256..280].fill(7);
                let dist_lens = [5u8; 32];
                let lt = HuffmanTable::from_lengths(&lit_lens)?;
                let dt = HuffmanTable::from_lengths(&dist_lens)?;
                inflate_huffman_block(&mut bits, &lt, &dt, &mut out, max_out)?;
            }
            2 => {
                let (lt, dt) = read_dynamic_trees(&mut bits)?;
                inflate_huffman_block(&mut bits, &lt, &dt, &mut out, max_out)?;
            }
            _ => return Err("invalid DEFLATE block type 3".to_owned()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn read_dynamic_trees(bits: &mut BitReader<'_>) -> Result<(HuffmanTable, HuffmanTable), String> {
    let hlit = bits.read(5)? as usize + 257;
    let hdist = bits.read(5)? as usize + 1;
    let hclen = bits.read(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("invalid DEFLATE dynamic tree sizes".to_owned());
    }
    let mut cl_lens = [0u8; 19];
    for &idx in &CODE_LEN_ORDER[..hclen] {
        cl_lens[idx] = bits.read(3)? as u8;
    }
    let cl_table = HuffmanTable::from_lengths(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = vec![0u8; total];
    let mut i = 0usize;
    while i < total {
        let sym = cl_table.decode(bits)?;
        if sym < 16 {
            lens[i] = sym as u8;
            i += 1;
        } else {
            let (val, rep) = match sym {
                16 => {
                    if i == 0 {
                        return Err("invalid DEFLATE repeat-previous code at index 0".to_owned());
                    }
                    (lens[i - 1], 3 + bits.read(2)? as usize)
                }
                17 => (0u8, 3 + bits.read(3)? as usize),
                18 => (0u8, 11 + bits.read(7)? as usize),
                _ => return Err("invalid DEFLATE code-length symbol".to_owned()),
            };
            if i + rep > total {
                return Err("DEFLATE dynamic code lengths overflow".to_owned());
            }
            lens[i..i + rep].fill(val);
            i += rep;
        }
    }
    Ok((
        HuffmanTable::from_lengths(&lens[..hlit])?,
        HuffmanTable::from_lengths(&lens[hlit..])?,
    ))
}

fn inflate_huffman_block(
    bits: &mut BitReader<'_>,
    lt: &HuffmanTable,
    dt: &HuffmanTable,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), String> {
    loop {
        let sym = lt.decode(bits)? as usize;
        if sym < 256 {
            if out.len() >= max_out {
                return Err("DEFLATE output exceeds expected size".to_owned());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let idx = sym - 257;
            let len = LEN_BASE[idx] as usize + bits.read(LEN_EXTRA[idx] as u32)? as usize;
            let dsym = dt.decode(bits)? as usize;
            if dsym >= DIST_BASE.len() {
                return Err(format!("invalid DEFLATE distance symbol {dsym}"));
            }
            let dist = DIST_BASE[dsym] as usize + bits.read(DIST_EXTRA[dsym] as u32)? as usize;
            if dist == 0 || dist > out.len() {
                return Err("DEFLATE back-reference out of range".to_owned());
            }
            if out.len().saturating_add(len) > max_out {
                return Err("DEFLATE output exceeds expected size".to_owned());
            }
            let start = out.len() - dist;
            for k in 0..len {
                let b = out[start + k];
                out.push(b);
            }
        } else {
            return Err(format!("invalid DEFLATE literal/length symbol {sym}"));
        }
    }
}
