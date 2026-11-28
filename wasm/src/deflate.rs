// Deflate by optimal parsing: matches found once (lz.rs), then a shortest-path pass over every position under a bit
// cost model, the model re-estimated from the previous pass's symbols, iterated; the stream split into blocks where
// their symbol statistics differ, each block parsed again under its own model, and written with its own optimal
// length-limited Huffman codes and the smallest run-length coded header.

use crate::huff;
use crate::lz::{self, Matches, F_EXACT};

/// One deflate symbol: a literal (dist 0, litlen = byte) or a match (litlen = length 3..258, dist 1..32768).
#[derive(Clone, Copy, Default)]
pub struct Sym {
    pub litlen: u16,
    pub dist: u16,
}

pub struct Tables {
    pub len_sym: [u16; 259],
    pub len_extra: [u8; 259],
    pub len_base: [u16; 29],
    pub len_ebits: [u8; 29],
    pub dist_base: [u16; 30],
    pub dist_ebits: [u8; 30],
}

pub const T: Tables = {
    let len_base: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    let len_ebits: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    let dist_base: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    let dist_ebits: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    let mut len_sym = [0u16; 259];
    let mut len_extra = [0u8; 259];
    let mut l = 3;
    while l <= 258 {
        let mut c = 28;
        while len_base[c] as usize > l {
            c -= 1;
        }
        len_sym[l] = 257 + c as u16;
        len_extra[l] = len_ebits[c];
        l += 1;
    }
    Tables { len_sym, len_extra, len_base, len_ebits, dist_base, dist_ebits }
};

#[inline(always)]
pub fn dist_code(d: usize) -> usize {
    if d <= 4 {
        d - 1
    } else {
        let d1 = (d - 1) as u32;
        let hb = 31 - d1.leading_zeros(); // highest bit
        ((hb as usize) << 1) | ((d1 >> (hb - 1)) & 1) as usize
    }
}

/// Per-symbol bit costs.
pub struct Model {
    pub lit: [f32; 256],
    pub len: [f32; 259],
    pub dist: [f32; 30],
}

impl Model {
    /// Costs from symbol counts (entropy, a zero count priced as one).
    pub fn from_counts(ll: &[u32; 286], dc: &[u32; 30]) -> Model {
        let mut m = Model { lit: [0.0; 256], len: [0.0; 259], dist: [0.0; 30] };
        let tl: u32 = ll.iter().sum();
        let td: u32 = dc.iter().sum();
        let lt = (tl.max(1) as f64).log2();
        let ld = (td.max(1) as f64).log2();
        let mut llc = [0f32; 286];
        for s in 0..286 {
            llc[s] = if ll[s] == 0 { (lt + zero_pen()) as f32 } else { (lt - (ll[s] as f64).log2()) as f32 };
        }
        for s in 0..256 {
            m.lit[s] = llc[s];
        }
        for l in 3..259 {
            m.len[l] = llc[T.len_sym[l] as usize] + T.len_extra[l] as f32;
        }
        for c in 0..30 {
            let b = if dc[c] == 0 { (ld + zero_pen()) as f32 } else { (ld - (dc[c] as f64).log2()) as f32 };
            m.dist[c] = b + T.dist_ebits[c] as f32;
        }
        m
    }

    /// Costs from a block's actual code lengths (unused symbols priced at `unused` bits).
    pub fn from_lengths(ll: &[u32; 286], dc: &[u32; 30], unused: f32) -> Model {
        let mut lll = [0u8; 286];
        let mut dl = [0u8; 30];
        huff::lengths(ll, 15, &mut lll);
        huff::lengths(dc, 15, &mut dl);
        let mut m = Model { lit: [0.0; 256], len: [0.0; 259], dist: [0.0; 30] };
        let c = |l: u8| if l == 0 { unused } else { l as f32 };
        for s in 0..256 {
            m.lit[s] = c(lll[s]);
        }
        for l in 3..259 {
            m.len[l] = c(lll[T.len_sym[l] as usize]) + T.len_extra[l] as f32;
        }
        for k in 0..30 {
            m.dist[k] = c(dl[k]) + T.dist_ebits[k] as f32;
        }
        m
    }

    /// Costs of the fixed Huffman code.
    pub fn fixed() -> Model {
        let mut m = Model { lit: [0.0; 256], len: [0.0; 259], dist: [0.0; 30] };
        for s in 0..256 {
            m.lit[s] = if s < 144 { 8.0 } else { 9.0 };
        }
        for l in 3..259 {
            let s = T.len_sym[l] as usize;
            m.len[l] = (if s < 280 { 7.0 } else { 8.0 }) + T.len_extra[l] as f32;
        }
        for c in 0..30 {
            m.dist[c] = 5.0 + T.dist_ebits[c] as f32;
        }
        m
    }
}

pub fn counts(syms: &[Sym]) -> ([u32; 286], [u32; 30]) {
    let mut ll = [0u32; 286];
    let mut dc = [0u32; 30];
    for s in syms {
        if s.dist == 0 {
            ll[s.litlen as usize] += 1;
        } else {
            ll[T.len_sym[s.litlen as usize] as usize] += 1;
            dc[dist_code(s.dist as usize)] += 1;
        }
    }
    ll[256] += 1;
    (ll, dc)
}

pub static mut RELAX: u64 = 0;
pub static mut HDR_BITS: u64 = 0;
pub static mut PASSES: u64 = 0;
pub static mut POS: u64 = 0;
pub static mut FOUND: u64 = 0;
pub static mut PATIENCE: u32 = 5;
pub static mut KICKS: u32 = 0;
pub static mut BASINS: u32 = 1;
pub static mut SPLIT_DP: u32 = 0;
pub static mut NO_FIXED: u32 = 0;
pub static mut SPLIT_GRAN: u32 = 1;
pub static mut RLE_HUFF: u32 = 0;
pub static mut HDR_DP: u32 = 1;
pub static mut ZERO_PEN10: u32 = 10;
pub static mut EXACT_TAIL: u32 = 0;

fn zero_pen() -> f64 {
    unsafe { ZERO_PEN10 as f64 / 10.0 }
}

/// Relax a run of lengths at one distance: cost[j] = min(cost[j], dc + lens[j]), back[j] = base + (j << 16) where
/// it improves. Written without branches so it vectorises.
#[inline(always)]
fn relax(cost: &mut [f32], back: &mut [u32], lens: &[f32], dc: f32, base: u32) {
    let n = cost.len().min(back.len()).min(lens.len());
    let (cost, back, lens) = (&mut cost[..n], &mut back[..n], &lens[..n]);
    for j in 0..n {
        let t = dc + lens[j];
        let m = t < cost[j];
        cost[j] = if m { t } else { cost[j] };
        back[j] = if m { base + ((j as u32) << 16) } else { back[j] };
    }
}

/// Shortest path over data[s..e) under `model`, matches from `m` (whose position 0 is `mstart`).
pub fn parse(d: &[u8], m: &Matches, mstart: usize, s: usize, e: usize, model: &Model, cost: &mut Vec<f32>, back: &mut Vec<u32>, out: &mut Vec<Sym>) {
    let n = e - s;
    unsafe {
        PASSES += 1;
        POS += n as u64;
    }
    cost.clear();
    cost.resize(n + 1, f32::INFINITY);
    back.clear();
    back.resize(n + 1, 0);
    cost[0] = 0.0;
    // The hot loop: raw pointers (every index is in range by construction: k + len <= n for every relaxed length,
    // cost and back hold n + 1 entries, model tables cover lengths 3..=258 and codes 0..30).
    unsafe {
        let costp = cost.as_mut_ptr();
        let backp = back.as_mut_ptr();
        let lenp = model.len.as_ptr();
        let litp = model.lit.as_ptr();
        let distp = model.dist.as_ptr();
        let offs = m.offsets.as_ptr().add(s - mstart);
        let pairs = m.pairs.as_ptr();
        let dp = d.as_ptr().add(s);
        for k in 0..n {
            let c = *costp.add(k);
            let lc = c + *litp.add(*dp.add(k) as usize);
            if lc < *costp.add(k + 1) {
                *costp.add(k + 1) = lc;
                *backp.add(k + 1) = 0;
            }
            let a = *offs.add(k) as usize;
            let b = *offs.add(k + 1) as usize;
            if a == b {
                continue;
            }
            let rem = n - k;
            if rem < 3 {
                continue;
            }
            let p0 = *pairs.add(a);
            if p0 & F_EXACT != 0 {
                for q in a..b {
                    let p = *pairs.add(q);
                    let len = lz::plen(p);
                    if len <= rem {
                        let t = c + *distp.add(lz::pcode(p)) + *lenp.add(len);
                        if t < *costp.add(k + len) {
                            *costp.add(k + len) = t;
                            *backp.add(k + len) = lz::pack(len, lz::pdist(p));
                        }
                    }
                }
                continue;
            }
            let mut best_dc = f32::INFINITY;
            let mut best_d = 0usize;
            let mut q = a;
            let mut hi = lz::plen(p0).min(rem);
            while q < b {
                let l_here = lz::plen(*pairs.add(q)).min(rem);
                while q < b && lz::plen(*pairs.add(q)).min(rem) == l_here {
                    let p = *pairs.add(q);
                    let dc = *distp.add(lz::pcode(p));
                    if dc < best_dc {
                        best_dc = dc;
                        best_d = lz::pdist(p);
                    }
                    q += 1;
                }
                let lo = if q < b { lz::plen(*pairs.add(q)).min(rem) + 1 } else { 3 }.max(3);
                if lo <= hi {
                    let cc = c + best_dc;
                    let base = lz::pack(lo, best_d);
                    if hi - lo >= 16 {
                        relax(
                            std::slice::from_raw_parts_mut(costp.add(k + lo), hi - lo + 1),
                            std::slice::from_raw_parts_mut(backp.add(k + lo), hi - lo + 1),
                            std::slice::from_raw_parts(lenp.add(lo), hi - lo + 1),
                            cc,
                            base,
                        );
                    } else {
                        for l in lo..=hi {
                            let t = cc + *lenp.add(l);
                            let cp = costp.add(k + l);
                            if t < *cp {
                                *cp = t;
                                *backp.add(k + l) = base + (((l - lo) as u32) << 16);
                            }
                        }
                    }
                }
                if lo <= 3 {
                    break;
                }
                hi = lo - 1;
            }
        }
    }
    // Trace back.
    let start = out.len();
    let mut k = n;
    while k > 0 {
        let b = back[k];
        if b == 0 {
            out.push(Sym { litlen: d[s + k - 1] as u16, dist: 0 });
            k -= 1;
        } else {
            let l = lz::plen(b);
            out.push(Sym { litlen: l as u16, dist: lz::pdist(b) as u16 });
            k -= l;
        }
    }
    out[start..].reverse();
}

/// The bits of one dynamic block of `syms` (header included), with its code lengths.
pub fn block_bits(syms: &[Sym]) -> u64 {
    let (ll, dc) = counts(syms);
    block_bits_counts(&ll, &dc)
}

/// Code lengths for a block's counts: plain optimal lengths, or lengths of run-friendly smoothed counts when those
/// make header plus data smaller. Returns the lengths and the dynamic block's bits (header included, 3-bit block
/// header included, extra bits included).
pub fn choose_lengths(ll: &[u32; 286], dc: &[u32; 30]) -> ([u8; 286], [u8; 30], u64) {
    let data_bits = |lll: &[u8; 286], dl: &[u8; 30]| -> u64 {
        let mut bits = 0u64;
        for s in 0..286 {
            bits += ll[s] as u64 * lll[s] as u64;
            if s >= 257 {
                bits += ll[s] as u64 * T.len_ebits[s - 257] as u64;
            }
        }
        for c in 0..30 {
            bits += dc[c] as u64 * (dl[c] as u64 + T.dist_ebits[c] as u64);
        }
        bits
    };
    let mut lll = [0u8; 286];
    let mut dl = [0u8; 30];
    huff::lengths(ll, 15, &mut lll);
    huff::lengths(dc, 15, &mut dl);
    if dl.iter().all(|&x| x == 0) {
        dl[0] = 1;
    }
    let best = 3 + huff::header_bits(&lll, &dl) + data_bits(&lll, &dl);
    if unsafe { RLE_HUFF } == 0 {
        return (lll, dl, best);
    }
    let rl = huff::rle_friendly(ll);
    let rd = huff::rle_friendly(dc);
    let mut l2 = [0u8; 286];
    let mut d2 = [0u8; 30];
    huff::lengths(&rl, 15, &mut l2);
    huff::lengths(&rd, 15, &mut d2);
    // every used symbol must keep a code
    for s in 0..286 {
        if ll[s] > 0 && l2[s] == 0 {
            return (lll, dl, best);
        }
    }
    for s in 0..30 {
        if dc[s] > 0 && d2[s] == 0 {
            return (lll, dl, best);
        }
    }
    if d2.iter().all(|&x| x == 0) {
        d2[0] = 1;
    }
    let alt = 3 + huff::header_bits(&l2, &d2) + data_bits(&l2, &d2);
    if alt < best {
        (l2, d2, alt)
    } else {
        (lll, dl, best)
    }
}

pub fn block_bits_counts(ll: &[u32; 286], dc: &[u32; 30]) -> u64 {
    if unsafe { RLE_HUFF } != 0 {
        let (_, _, b) = choose_lengths(ll, dc);
        return b.min(fixed_bits_counts(ll, dc));
    }
    let mut lll = [0u8; 286];
    let mut dl = [0u8; 30];
    huff::lengths(ll, 15, &mut lll);
    huff::lengths(dc, 15, &mut dl);
    let mut bits = 3 + huff::header_bits(&lll, &dl);
    for s in 0..286 {
        bits += ll[s] as u64 * lll[s] as u64;
        if s >= 257 {
            bits += ll[s] as u64 * T.len_ebits[s - 257] as u64;
        }
    }
    for c in 0..30 {
        bits += dc[c] as u64 * (dl[c] as u64 + T.dist_ebits[c] as u64);
    }
    bits.min(fixed_bits_counts(ll, dc))
}

pub fn fixed_bits_counts(ll: &[u32; 286], dc: &[u32; 30]) -> u64 {
    let mut bits = 3u64;
    for s in 0..286 {
        let l = if s < 144 { 8 } else if s < 256 { 9 } else if s < 280 { 7 } else { 8 };
        bits += ll[s] as u64 * l;
        if s >= 257 {
            bits += ll[s] as u64 * T.len_ebits[s - 257] as u64;
        }
    }
    for c in 0..30 {
        bits += dc[c] as u64 * (5 + T.dist_ebits[c] as u64);
    }
    bits
}

pub struct BitWriter {
    pub out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    pub fn new() -> BitWriter {
        BitWriter { out: Vec::new(), acc: 0, n: 0 }
    }
    #[inline(always)]
    pub fn put(&mut self, v: u32, bits: u32) {
        self.acc |= (v as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    pub fn finish(&mut self) {
        if self.n > 0 {
            self.out.push(self.acc as u8);
            self.acc = 0;
            self.n = 0;
        }
    }
}

/// Write one block of `syms` (dynamic or fixed, whichever is smaller).
pub fn write_block(w: &mut BitWriter, syms: &[Sym], last: bool) {
    let (ll, dc) = counts(syms);
    let (mut lll, mut dl, _) = choose_lengths(&ll, &dc);
    let hdr = if unsafe { HDR_DP } != 0 { huff::header_best(&lll, &dl) } else { huff::header(&lll, &dl) };
    unsafe { HDR_BITS += hdr.bits; }
    let mut dyn_bits = 3 + hdr.bits;
    for s in 0..286 {
        dyn_bits += ll[s] as u64 * lll[s] as u64;
    }
    for c in 0..30 {
        dyn_bits += dc[c] as u64 * dl[c] as u64;
    }
    let fixed = fixed_bits_counts(&ll, &dc);
    let mut fixed_extra = 0u64;
    for s in 257..286 {
        fixed_extra += ll[s] as u64 * T.len_ebits[s - 257] as u64;
    }
    for c in 0..30 {
        fixed_extra += dc[c] as u64 * T.dist_ebits[c] as u64;
    }
    let use_fixed = fixed - fixed_extra < dyn_bits && unsafe { NO_FIXED } == 0;
    w.put(last as u32, 1);
    if use_fixed {
        w.put(1, 2);
        let mut fl = [0u8; 288];
        for s in 0..288 {
            fl[s] = if s < 144 { 8 } else if s < 256 { 9 } else if s < 280 { 7 } else { 8 };
        }
        lll.copy_from_slice(&fl[..286]);
        dl = [5u8; 30];
    } else {
        w.put(2, 2);
        w.put((hdr.hlit - 257) as u32, 5);
        w.put((hdr.hdist - 1) as u32, 5);
        w.put((hdr.hclen - 4) as u32, 4);
        for k in 0..hdr.hclen {
            w.put(hdr.cl_lens[huff::CL_ORDER[k]] as u32, 3);
        }
        let mut clc = [0u16; 19];
        huff::codes(&hdr.cl_lens, &mut clc);
        for &(s, x) in hdr.tokens.iter() {
            w.put(clc[s as usize] as u32, hdr.cl_lens[s as usize] as u32);
            match s {
                16 => w.put(x as u32, 2),
                17 => w.put(x as u32, 3),
                18 => w.put(x as u32, 7),
                _ => {}
            }
        }
    }
    let mut llc = [0u16; 286];
    let mut dcode = [0u16; 30];
    if use_fixed {
        // the fixed code is defined over all 288 lengths (and 32 distance codes): build it from them
        let mut fl = [0u8; 288];
        for s in 0..288 {
            fl[s] = if s < 144 { 8 } else if s < 256 { 9 } else if s < 280 { 7 } else { 8 };
        }
        let mut fc = [0u16; 288];
        huff::codes(&fl, &mut fc);
        llc.copy_from_slice(&fc[..286]);
        let fd = [5u8; 32];
        let mut fdc = [0u16; 32];
        huff::codes(&fd, &mut fdc);
        dcode.copy_from_slice(&fdc[..30]);
    } else {
        huff::codes(&lll, &mut llc);
        huff::codes(&dl, &mut dcode);
    }
    for s in syms {
        if s.dist == 0 {
            let v = s.litlen as usize;
            w.put(llc[v] as u32, lll[v] as u32);
        } else {
            let l = s.litlen as usize;
            let ls = T.len_sym[l] as usize;
            w.put(llc[ls] as u32, lll[ls] as u32);
            let eb = T.len_extra[l] as u32;
            if eb > 0 {
                w.put((l - T.len_base[ls - 257] as usize) as u32, eb);
            }
            let d = s.dist as usize;
            let dcd = dist_code(d);
            w.put(dcode[dcd] as u32, dl[dcd] as u32);
            let deb = T.dist_ebits[dcd] as u32;
            if deb > 0 {
                w.put((d - T.dist_base[dcd] as usize) as u32, deb);
            }
        }
    }
    w.put(llc[256] as u32, lll[256] as u32);
}

/// Settings of one compression.
#[derive(Clone, Copy)]
pub struct Params {
    pub mf: lz::MfParams,
    /// Iterations of the whole-stream parse before splitting.
    pub global_iters: u32,
    /// Iterations of each block's parse after splitting.
    pub block_iters: u32,
    /// Candidate split points: every `row` input bytes.
    pub row: usize,
    /// Re-split rounds after the per-block parses.
    pub rounds: u32,
}

/// Symbol index at which each candidate boundary (input positions multiples of `row`) falls, from the symbol list.
fn boundaries(syms: &[Sym], row: usize, n: usize) -> (Vec<usize>, Vec<usize>) {
    // returns (input positions, symbol indices) of candidates where a symbol starts exactly at a multiple of row, or the
    // first symbol after it.
    let mut pos_list = vec![0usize];
    let mut sym_list = vec![0usize];
    let mut p = 0usize;
    let mut next = row;
    for (k, s) in syms.iter().enumerate() {
        if p >= next && p < n {
            pos_list.push(p);
            sym_list.push(k);
            while next <= p {
                next += row;
            }
        }
        p += if s.dist == 0 { 1 } else { s.litlen as usize };
    }
    pos_list.push(n);
    sym_list.push(syms.len());
    (pos_list, sym_list)
}

struct Prefix {
    ll: Vec<[u32; 286]>,
    dc: Vec<[u32; 30]>,
}

fn range_bits(pf: &Prefix, a: usize, b: usize) -> u64 {
    let mut ll = [0u32; 286];
    let mut dc = [0u32; 30];
    for s in 0..286 {
        ll[s] = pf.ll[b][s] - pf.ll[a][s];
    }
    for s in 0..30 {
        dc[s] = pf.dc[b][s] - pf.dc[a][s];
    }
    ll[256] += 1;
    block_bits_counts(&ll, &dc)
}

/// Split the candidate range [a, b) recursively where a split saves bits; pushes chosen cut indices.
fn split_rec(pf: &Prefix, a: usize, b: usize, whole: u64, cuts: &mut Vec<usize>, depth: u32) {
    if b - a < 2 || depth > 40 {
        return;
    }
    let mut best = u64::MAX;
    let mut at = 0;
    let mut lb = 0;
    let mut rb = 0;
    // coarse search then refine
    let span = b - a;
    let step = if span > 4096 { span / 1024 } else { 1 };
    let mut c = a + 1;
    while c < b {
        let l = range_bits(pf, a, c);
        let r = range_bits(pf, c, b);
        if l + r < best {
            best = l + r;
            at = c;
            lb = l;
            rb = r;
        }
        c += step;
    }
    if step > 1 {
        let lo = at.saturating_sub(step).max(a + 1);
        let hi = (at + step).min(b);
        for c in lo..hi {
            let l = range_bits(pf, a, c);
            let r = range_bits(pf, c, b);
            if l + r < best {
                best = l + r;
                at = c;
                lb = l;
                rb = r;
            }
        }
    }
    if best + 8 < whole {
        split_rec(pf, a, at, lb, cuts, depth + 1);
        cuts.push(at);
        split_rec(pf, at, b, rb, cuts, depth + 1);
    }
}

/// A block's bits from the counts between two prefix points: fast Huffman lengths, one header tokenisation.
fn range_bits_fast(pf: &Prefix, a: usize, b: usize) -> u64 {
    let mut ll = [0u32; 286];
    let mut dc = [0u32; 30];
    for s in 0..286 {
        ll[s] = pf.ll[b][s] - pf.ll[a][s];
    }
    for s in 0..30 {
        dc[s] = pf.dc[b][s] - pf.dc[a][s];
    }
    ll[256] += 1;
    let mut lll = [0u8; 286];
    let mut dl = [0u8; 30];
    huff::lengths_fast(&ll, 15, &mut lll);
    huff::lengths_fast(&dc, 15, &mut dl);
    let mut bits = 3 + huff::header_bits_one(&lll, &dl);
    for s in 0..286 {
        bits += ll[s] as u64 * lll[s] as u64;
        if s >= 257 {
            bits += ll[s] as u64 * T.len_ebits[s - 257] as u64;
        }
    }
    for c in 0..30 {
        bits += dc[c] as u64 * (dl[c] as u64 + T.dist_ebits[c] as u64);
    }
    bits
}

/// Block boundaries by dynamic programming over every candidate with fast exact-ish costs, blocks of at most
/// `span` candidates, then each cut moved locally by exact costs.
fn split_dp_fast(pf: &Prefix, k: usize, span: usize) -> Vec<usize> {
    let mut best = vec![u64::MAX; k + 1];
    let mut from = vec![0usize; k + 1];
    best[0] = 0;
    for j in 1..=k {
        let i0 = j.saturating_sub(span);
        for i in i0..j {
            if best[i] == u64::MAX {
                continue;
            }
            let c = best[i] + range_bits_fast(pf, i, j);
            if c < best[j] {
                best[j] = c;
                from[j] = i;
            }
        }
    }
    let mut cuts = Vec::new();
    let mut j = k;
    while j > 0 {
        cuts.push(j);
        j = from[j];
    }
    cuts.push(0);
    cuts.reverse();
    let mut t = 1;
    while t + 1 < cuts.len() {
        let (a, b) = (cuts[t - 1], cuts[t + 1]);
        let merged = range_bits(pf, a, b);
        let mut bc = cuts[t];
        let mut bv = range_bits(pf, a, bc) + range_bits(pf, bc, b);
        let lo = cuts[t].saturating_sub(2).max(a + 1);
        let hi = (cuts[t] + 2).min(b - 1);
        for c in lo..=hi {
            let v = range_bits(pf, a, c) + range_bits(pf, c, b);
            if v < bv {
                bv = v;
                bc = c;
            }
        }
        if merged <= bv {
            cuts.remove(t);
            continue;
        }
        cuts[t] = bc;
        t += 1;
    }
    cuts
}

/// An estimate of a block's bits from its symbol counts: entropy plus extra bits plus a header guess.
fn range_est(pf: &Prefix, a: usize, b: usize, flog: &[f32]) -> f32 {
    let mut bits = 0f32;
    let mut nl = 1u32; // end of block
    let mut used = 1u32;
    let mut sl = 0f32;
    for s in 0..286 {
        let f = pf.ll[b][s] - pf.ll[a][s];
        if f > 0 {
            nl += f;
            used += 1;
            sl += if (f as usize) < flog.len() { flog[f as usize] } else { f as f32 * (f as f32).log2() };
            if s >= 257 {
                bits += (f * T.len_ebits[s - 257] as u32) as f32;
            }
        }
    }
    bits += nl as f32 * (nl as f32).log2() - sl;
    let mut nd = 0u32;
    let mut sd = 0f32;
    for c in 0..30 {
        let f = pf.dc[b][c] - pf.dc[a][c];
        if f > 0 {
            nd += f;
            used += 1;
            sd += if (f as usize) < flog.len() { flog[f as usize] } else { f as f32 * (f as f32).log2() };
            bits += (f * T.dist_ebits[c] as u32) as f32;
        }
    }
    if nd > 0 {
        bits += nd as f32 * (nd as f32).log2() - sd;
    }
    bits + 40.0 + 4.0 * used as f32
}

/// Block boundaries chosen by dynamic programming over every candidate (estimated costs), then each cut moved
/// locally by exact costs.
fn split_dp_est(pf: &Prefix, k: usize) -> Vec<usize> {
    let mut flog = vec![0f32; 65536];
    for f in 1..65536usize {
        flog[f] = f as f32 * (f as f32).log2();
    }
    let mut best = vec![f32::INFINITY; k + 1];
    let mut from = vec![0usize; k + 1];
    best[0] = 0.0;
    for j in 1..=k {
        for i in 0..j {
            let c = best[i] + range_est(pf, i, j, &flog);
            if c < best[j] {
                best[j] = c;
                from[j] = i;
            }
        }
    }
    let mut cuts = Vec::new();
    let mut j = k;
    while j > 0 {
        cuts.push(j);
        j = from[j];
    }
    cuts.push(0);
    cuts.reverse();
    // exact local moves, and merges that pay
    let mut t = 1;
    while t + 1 < cuts.len() {
        let (a, b) = (cuts[t - 1], cuts[t + 1]);
        let merged = range_bits(pf, a, b);
        let mut bc = cuts[t];
        let mut bv = range_bits(pf, a, bc) + range_bits(pf, bc, b);
        let lo = cuts[t].saturating_sub(3).max(a + 1);
        let hi = (cuts[t] + 3).min(b - 1);
        for c in lo..=hi {
            let v = range_bits(pf, a, c) + range_bits(pf, c, b);
            if v < bv {
                bv = v;
                bc = c;
            }
        }
        if merged <= bv {
            cuts.remove(t);
            continue;
        }
        cuts[t] = bc;
        t += 1;
    }
    cuts
}

/// Block boundaries chosen by dynamic programming over candidate points every `g` rows (exact block costs).
fn split_dp(pf: &Prefix, pos: &[usize], g: usize) -> Vec<usize> {
    let k = pos.len() - 1; // candidates 0..=k (k = end)
    let mut cands: Vec<usize> = (0..k).step_by(g.max(1)).collect();
    cands.push(k);
    let m = cands.len();
    let mut best = vec![u64::MAX; m];
    let mut from = vec![0usize; m];
    best[0] = 0;
    for j in 1..m {
        for i in 0..j {
            if best[i] == u64::MAX {
                continue;
            }
            let c = best[i] + range_bits(pf, cands[i], cands[j]);
            if c < best[j] {
                best[j] = c;
                from[j] = i;
            }
        }
    }
    let mut cuts = Vec::new();
    let mut j = m - 1;
    while j > 0 {
        cuts.push(cands[j]);
        j = from[j];
    }
    cuts.push(0);
    cuts.reverse();
    // local refinement of each inner cut, one candidate step at a time
    for t in 1..cuts.len() - 1 {
        let (a, b) = (cuts[t - 1], cuts[t + 1]);
        let mut bc = cuts[t];
        let mut bv = range_bits(pf, a, bc) + range_bits(pf, bc, b);
        let lo = cuts[t].saturating_sub(g).max(a + 1);
        let hi = (cuts[t] + g).min(b - 1);
        for c in lo..=hi {
            let v = range_bits(pf, a, c) + range_bits(pf, c, b);
            if v < bv {
                bv = v;
                bc = c;
            }
        }
        cuts[t] = bc;
    }
    cuts
}

/// Block boundaries (input positions) for a symbol list over n input bytes.
pub fn split(syms: &[Sym], row: usize, n: usize) -> Vec<usize> {
    let (pos, sidx) = boundaries(syms, row, n);
    let k = pos.len();
    let mut pf = Prefix { ll: vec![[0u32; 286]; k], dc: vec![[0u32; 30]; k] };
    let mut cur_ll = [0u32; 286];
    let mut cur_dc = [0u32; 30];
    let mut j = 0;
    for c in 0..k {
        while j < sidx[c] {
            let s = syms[j];
            if s.dist == 0 {
                cur_ll[s.litlen as usize] += 1;
            } else {
                cur_ll[T.len_sym[s.litlen as usize] as usize] += 1;
                cur_dc[dist_code(s.dist as usize)] += 1;
            }
            j += 1;
        }
        pf.ll[c] = cur_ll;
        pf.dc[c] = cur_dc;
    }
    if unsafe { SPLIT_DP } >= 500 && unsafe { SPLIT_DP } < 999 {
        let span = (unsafe { SPLIT_DP } - 500) as usize;
        let cuts = split_dp_fast(&pf, k - 1, if span == 0 { usize::MAX } else { span });
        return cuts.iter().map(|&c| pos[c]).collect();
    }
    if unsafe { SPLIT_DP } == 999 {
        let cuts = split_dp_est(&pf, k - 1);
        return cuts.iter().map(|&c| pos[c]).collect();
    }
    if unsafe { SPLIT_DP } > 0 {
        let g = ((k - 1) / unsafe { SPLIT_DP } as usize).max(1);
        let cuts = split_dp(&pf, &pos, g);
        return cuts.iter().map(|&c| pos[c]).collect();
    }
    let whole = range_bits(&pf, 0, k - 1);
    let mut cuts = Vec::new();
    split_rec(&pf, 0, k - 1, whole, &mut cuts, 0);
    let mut out = vec![0usize];
    for c in cuts {
        out.push(pos[c]);
    }
    out.push(n);
    out
}

fn total_bits(blocks: &[Vec<Sym>]) -> u64 {
    blocks.iter().map(|b| block_bits(b)).sum()
}

/// Compress data[0..n) (the raw filtered image) into a raw deflate stream.
pub fn deflate(d: &[u8], p: &Params) -> Vec<u8> {
    write(&deflate_blocks(d, p))
}

/// Write blocks of symbols as one deflate stream.
pub fn write(blocks: &[Vec<Sym>]) -> Vec<u8> {
    unsafe { HDR_BITS = 0; }
    let mut w = BitWriter::new();
    let nb = blocks.len();
    for (i, b) in blocks.iter().enumerate() {
        write_block(&mut w, b, i + 1 == nb);
    }
    w.finish();
    crate::dbg(40, unsafe { (HDR_BITS / 8) as u32 }, nb as u32);
    w.out
}

/// Bits each row (of `rowlen` input bytes) costs in the blocks' own codes; a match's bits are shared over the bytes
/// it covers. Block headers are spread over their blocks' bytes.
pub fn row_bits(blocks: &[Vec<Sym>], rowlen: usize, nrows: usize) -> Vec<f64> {
    let mut out = vec![0f64; nrows];
    let mut pos = 0usize;
    for b in blocks {
        let (ll, dc) = counts(b);
        let mut lll = [0u8; 286];
        let mut dl = [0u8; 30];
        huff::lengths(&ll, 15, &mut lll);
        huff::lengths(&dc, 15, &mut dl);
        let hdr = huff::header_bits(&lll, &dl) as f64;
        let blen: usize = b.iter().map(|s| if s.dist == 0 { 1 } else { s.litlen as usize }).sum();
        let per = hdr / blen.max(1) as f64;
        for s in b {
            let (len, bits) = if s.dist == 0 {
                (1usize, lll[s.litlen as usize] as f64)
            } else {
                let l = s.litlen as usize;
                let ls = T.len_sym[l] as usize;
                let dcd = dist_code(s.dist as usize);
                (l, (lll[ls] + T.len_extra[l] + dl[dcd] + T.dist_ebits[dcd]) as f64)
            };
            let per_byte = bits / len as f64 + per;
            let mut q = pos;
            let end = pos + len;
            while q < end {
                let r = q / rowlen;
                let row_end = ((r + 1) * rowlen).min(end);
                out[r.min(nrows - 1)] += per_byte * (row_end - q) as f64;
                q = row_end;
            }
            pos = end;
        }
    }
    out
}

pub fn deflate_blocks(d: &[u8], p: &Params) -> Vec<Vec<Sym>> {
    let n = d.len();
    let m = lz::find(d, 0, n, &p.mf);
    unsafe { FOUND += 3 * n as u64 };
    crate::dbg(30, m.pairs.len() as u32, n as u32);
    let mut cost = Vec::new();
    let mut back = Vec::new();
    // Whole-stream passes, the first priced by a quick lazy parse's statistics.
    let mut lazy_syms: Vec<Sym> = Vec::new();
    let mut model = {
        let mut e = crate::est::Est::new();
        e.parse(d, [p.mf.extra[0], p.mf.extra[1]], 16);
        let (ll, dc) = counts(&e.syms);
        if p.global_iters == 0 {
            lazy_syms = std::mem::take(&mut e.syms);
        }
        Model::from_counts(&ll, &dc)
    };
    let mut syms: Vec<Sym> = Vec::new();
    let mut best_syms: Vec<Sym> = lazy_syms;
    let mut best_bits = if best_syms.is_empty() { u64::MAX } else { 0 };
    for _ in 0..p.global_iters {
        syms.clear();
        parse(d, &m, 0, 0, n, &model, &mut cost, &mut back, &mut syms);
        let b = block_bits(&syms);
        crate::dbg(10, b as u32 / 8, syms.len() as u32);
        if b < best_bits {
            best_bits = b;
            best_syms = syms.clone();
        }
        let (ll, dc) = counts(&syms);
        model = Model::from_counts(&ll, &dc);
    }
    let mut syms = best_syms;
    let mut blocks_out: Vec<Vec<Sym>> = Vec::new();
    let mut cuts = {
        let saved = unsafe { SPLIT_DP };
        if saved >= 1000 {
            unsafe { SPLIT_DP = saved % 1000 };
        }
        let c = split(&syms, (p.row / unsafe { SPLIT_GRAN } as usize).max(64), n);
        unsafe { SPLIT_DP = saved };
        c
    };
    crate::dbg(12, cuts.len() as u32 - 1, {
        let mut t = 0u64;
        let mut pos = 0usize;
        let mut bi = 0usize;
        let mut st = 0usize;
        for (k, s) in syms.iter().enumerate() {
            if pos >= cuts[bi + 1] && bi + 2 < cuts.len() {
                t += block_bits(&syms[st..k]);
                st = k;
                bi += 1;
            }
            pos += if s.dist == 0 { 1 } else { s.litlen as usize };
        }
        t += block_bits(&syms[st..]);
        (t / 8) as u32
    });
    for round in 0..p.rounds.max(1) {
        let mut blocks: Vec<Vec<Sym>> = Vec::new();
        // symbols of each block from the current parse (cut at boundaries; a boundary always falls on a symbol start
        // because split() takes positions where symbols start).
        let mut bi = 0;
        let mut pos = 0usize;
        let mut cur: Vec<Sym> = Vec::new();
        for s in syms.iter() {
            if pos >= cuts[bi + 1] && bi + 2 < cuts.len() {
                blocks.push(std::mem::take(&mut cur));
                bi += 1;
            }
            cur.push(*s);
            pos += if s.dist == 0 { 1 } else { s.litlen as usize };
        }
        blocks.push(cur);
        while blocks.len() < cuts.len() - 1 {
            blocks.push(Vec::new());
        }
        // Per-block iterations.
        for (bi, blk) in blocks.iter_mut().enumerate() {
            let (bs, be) = (cuts[bi], cuts[bi + 1]);
            let mut best = block_bits(blk);
            let mut cand = Vec::new();
            let basins = unsafe { BASINS };
            let start_syms = blk.clone();
            let mut overall: Option<(u64, Vec<Sym>)> = None;
            for basin in 0..basins {
            if basin > 0 {
                // another start: the block parsed under the fixed code's costs (or uniform literal costs)
                let model = if basin == 1 { Model::fixed() } else { let (ll, dc) = counts(&start_syms); let mut m = Model::from_counts(&ll, &dc); for x in m.lit.iter_mut() { *x = 8.0; } m };
                let mut init = Vec::new();
                parse(d, &m, 0, bs, be, &model, &mut cost, &mut back, &mut init);
                *blk = init;
                best = block_bits(blk);
            }
            let mut last: Vec<Sym> = blk.clone();
                let mut misses = 0;
                let mut kicks = 0;
                let mut rng: u32 = 0x9E3779B9 ^ (bs as u32);
                for _ in 0..p.block_iters {
                    let (mut ll, mut dc) = counts(&last);
                    if misses > 0 {
                        // blend with the best so far when the last pass did not improve
                        let (bl, bd) = counts(blk);
                        for i in 0..286 {
                            ll[i] += bl[i];
                        }
                        for i in 0..30 {
                            dc[i] += bd[i];
                        }
                    }
                    if misses > unsafe { PATIENCE } {
                        // stuck: perturb the best's statistics (deterministic) and go on from there
                        if kicks >= unsafe { KICKS } {
                            break;
                        }
                        kicks += 1;
                        misses = 1;
                        let (bl, bd) = counts(blk);
                        ll = bl;
                        dc = bd;
                        let mut next = || {
                            rng ^= rng << 13;
                            rng ^= rng >> 17;
                            rng ^= rng << 5;
                            rng
                        };
                        for i in 0..286 {
                            if next() % 3 == 0 {
                                ll[i] = ll[i] * 3 / 4 + (next() % 2);
                            }
                        }
                        for i in 0..30 {
                            if next() % 3 == 0 {
                                dc[i] = dc[i] * 3 / 4 + (next() % 2);
                            }
                        }
                    }
                    let model = Model::from_counts(&ll, &dc);
                    cand.clear();
                    crate::dbg(90, 0, 0);
                    parse(d, &m, 0, bs, be, &model, &mut cost, &mut back, &mut cand);
                    crate::dbg(91, 0, 0);
                    let b = block_bits(&cand);
                    crate::dbg(92, 0, 0);
                    if b < best {
                        best = b;
                        blk.clone_from(&cand);
                        misses = 0;
                    } else {
                        misses += 1;
                    }
                    std::mem::swap(&mut last, &mut cand);
                }
    
            if overall.as_ref().map_or(true, |o| best < o.0) {
                overall = Some((best, blk.clone()));
            }
            }
            let (ob, os) = overall.unwrap();
            best = ob;
            *blk = os;
            for _ in 0..unsafe { EXACT_TAIL } {
                let (ll, dc) = counts(blk);
                let model = Model::from_lengths(&ll, &dc, 14.0);
                cand.clear();
                parse(d, &m, 0, bs, be, &model, &mut cost, &mut back, &mut cand);
                let b = block_bits(&cand);
                if b < best {
                    best = b;
                    blk.clone_from(&cand);
                } else {
                    break;
                }
            }
            crate::dbg(13, bi as u32, (best / 8) as u32);
        }
        let tb = total_bits(&blocks);
        crate::dbg(31, unsafe { (RELAX / 1000) as u32 }, unsafe { (POS / 1000) as u32 });
        crate::dbg(11, tb as u32 / 8, blocks.len() as u32);
        if blocks_out.is_empty() || tb < total_bits(&blocks_out) {
            blocks_out = blocks;
        }
        if round + 1 < p.rounds {
            syms = blocks_out.concat();
            let mode = unsafe { SPLIT_DP };
            let saved = mode;
            // alternate split strategies between rounds (mode >= 1000: the first split uses mode % 1000, then the
            // greedy split and that one in turn)
            if mode >= 1000 {
                unsafe { SPLIT_DP = if round % 2 == 0 { 0 } else { mode % 1000 } };
            }
            cuts = split(&syms, (p.row / unsafe { SPLIT_GRAN } as usize).max(64), n);
            unsafe { SPLIT_DP = saved };
        }
    }
    blocks_out
}
