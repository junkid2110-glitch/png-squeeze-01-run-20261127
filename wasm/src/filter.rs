// PNG row filters and per-row filter plans.

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let pa = (p - a as i16).abs();
    let pb = (p - b as i16).abs();
    let pc = (p - c as i16).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Filter one row `cur` (prev = the row above, zeros for the first) by type t into out.
pub fn filter_row(t: u8, cur: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) {
    let n = cur.len();
    match t {
        0 => out[..n].copy_from_slice(cur),
        1 => {
            out[..bpp].copy_from_slice(&cur[..bpp]);
            for i in bpp..n {
                out[i] = cur[i].wrapping_sub(cur[i - bpp]);
            }
        }
        2 => {
            for i in 0..n {
                out[i] = cur[i].wrapping_sub(prev[i]);
            }
        }
        3 => {
            for i in 0..bpp {
                out[i] = cur[i].wrapping_sub(prev[i] >> 1);
            }
            for i in bpp..n {
                out[i] = cur[i].wrapping_sub(((cur[i - bpp] as u16 + prev[i] as u16) >> 1) as u8);
            }
        }
        _ => {
            for i in 0..bpp {
                out[i] = cur[i].wrapping_sub(prev[i]);
            }
            for i in bpp..n {
                out[i] = cur[i].wrapping_sub(paeth(cur[i - bpp], prev[i], prev[i - bpp]));
            }
        }
    }
}

/// The raw data (filter byte + filtered row, per row) for a plan of one filter type per row.
pub fn apply(samples: &[u8], w: usize, h: usize, bpp: usize, plan: &[u8]) -> Vec<u8> {
    let stride = w * bpp;
    let zero = vec![0u8; stride];
    let mut raw = vec![0u8; h * (stride + 1)];
    for y in 0..h {
        let cur = &samples[y * stride..(y + 1) * stride];
        let prev = if y == 0 { &zero[..] } else { &samples[(y - 1) * stride..y * stride] };
        let at = y * (stride + 1);
        raw[at] = plan[y];
        filter_row(plan[y], cur, prev, bpp, &mut raw[at + 1..at + 1 + stride]);
    }
    raw
}

/// The minimum-sum-of-absolute-differences plan (PNG spec heuristic).
pub fn minsum(samples: &[u8], w: usize, h: usize, bpp: usize) -> Vec<u8> {
    let stride = w * bpp;
    let zero = vec![0u8; stride];
    let mut buf = vec![0u8; stride];
    let mut plan = vec![0u8; h];
    for y in 0..h {
        let cur = &samples[y * stride..(y + 1) * stride];
        let prev = if y == 0 { &zero[..] } else { &samples[(y - 1) * stride..y * stride] };
        let mut best = u64::MAX;
        for t in 0..5u8 {
            filter_row(t, cur, prev, bpp, &mut buf);
            let s: u64 = buf.iter().map(|&b| (b as i8).unsigned_abs() as u64).sum();
            if s < best {
                best = s;
                plan[y] = t;
            }
        }
    }
    plan
}

/// The plan with each row's filter chosen by an incremental compression estimate: each candidate row is parsed
/// greedily against the rows already chosen (hash chains over a 32 KiB window) and priced by adaptive symbol
/// statistics of what was chosen so far.
pub fn brute(samples: &[u8], w: usize, h: usize, bpp: usize, depth: u32, switch: f64) -> Vec<u8> {
    brute_x(samples, w, h, bpp, depth, switch, false)
}

/// Brute force with the image's 2D distances tried first and matches kept only when cheaper than literals.
pub fn brute_x(samples: &[u8], w: usize, h: usize, bpp: usize, depth: u32, switch: f64, smart: bool) -> Vec<u8> {
    let stride = w * bpp;
    let rowlen = stride + 1;
    let total = h * rowlen;
    let zero = vec![0u8; stride];
    let mut est = Inc::new(total, depth);
    unsafe { crate::est::PLANW += total as u64 * 6 };
    if smart {
        est.extra = [bpp, rowlen];
        est.lit_check = true;
    }
    let mut plan = vec![0u8; h];
    let mut cand: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; rowlen]).collect();
    for y in 0..h {
        let cur = &samples[y * stride..(y + 1) * stride];
        let prev = if y == 0 { &zero[..] } else { &samples[(y - 1) * stride..y * stride] };
        let mut best = f64::INFINITY;
        let mut bt = 0usize;
        est.refresh_costs();
        for t in 0..5usize {
            cand[t][0] = t as u8;
            filter_row(t as u8, cur, prev, bpp, &mut cand[t][1..]);
            let c = est.eval(&cand[t], false) + if y > 0 && t as u8 != plan[y - 1] { switch } else { 0.0 };
            if c < best {
                best = c;
                bt = t;
            }
        }
        plan[y] = bt as u8;
        est.eval(&cand[bt], true);
    }
    plan
}

const HB: u32 = 16;
const HS: usize = 1 << HB;
const WIN: usize = 32768;

/// Incremental greedy-parse cost estimator.
pub struct Inc {
    buf: Vec<u8>,
    len: usize,
    head: Vec<i32>,
    prev: Vec<i32>,
    depth: u32,
    ll: [f64; 286],
    dc: [f64; 30],
    llc: [f32; 286],
    dcc: [f32; 30],
    undo: Vec<(u32, i32)>,
    extra: [usize; 2],
    lit_check: bool,
}

#[inline(always)]
fn h3(b: &[u8], i: usize) -> usize {
    let v = (b[i] as u32) | ((b[i + 1] as u32) << 8) | ((b[i + 2] as u32) << 16);
    (v.wrapping_mul(0x9E3779B1) >> (32 - HB)) as usize
}

impl Inc {
    pub fn new(total: usize, depth: u32) -> Inc {
        let mut s = Inc {
            buf: vec![0u8; total + 8],
            len: 0,
            head: vec![-1; HS],
            prev: vec![-1; total + 8],
            depth,
            ll: [0.0; 286],
            dc: [0.0; 30],
            llc: [0.0; 286],
            dcc: [0.0; 30],
            undo: Vec::new(),
            extra: [0, 0],
            lit_check: false,
        };
        // a mild prior
        for x in s.ll.iter_mut() {
            *x = 0.5;
        }
        for x in s.dc.iter_mut() {
            *x = 0.5;
        }
        s
    }

    pub fn refresh_costs(&mut self) {
        let tl: f64 = self.ll.iter().sum();
        let td: f64 = self.dc.iter().sum();
        for s in 0..286 {
            let mut c = (tl / self.ll[s]).log2();
            if s >= 257 {
                c += crate::deflate::T.len_ebits[s - 257] as f64;
            }
            self.llc[s] = c as f32;
        }
        for d in 0..30 {
            self.dcc[d] = ((td / self.dc[d]).log2() + crate::deflate::T.dist_ebits[d] as f64) as f32;
        }
    }

    /// Price `row` appended after what is committed; commit it when `commit`.
    pub fn eval(&mut self, row: &[u8], commit: bool) -> f64 {
        let start = self.len;
        let n = row.len();
        self.buf[start..start + n].copy_from_slice(row);
        let end = start + n;
        self.undo.clear();
        // positions before start whose 3-byte hash needed this row's bytes: insert them now.
        let first = start.saturating_sub(2);
        let mut ins = first;
        let mut cost = 0f64;
        let mut i = start;
        let t = &crate::deflate::T;
        while i < end {
            // insert positions up to i
            while ins <= i && ins + 2 < end {
                let h = h3(&self.buf, ins);
                if !commit {
                    self.undo.push((h as u32, self.head[h]));
                }
                self.prev[ins] = self.head[h];
                self.head[h] = ins as i32;
                ins += 1;
            }
            let mut best_len = 0usize;
            let mut best_d = 0usize;
            if i + 2 < end {
                let lim = (end - i).min(258);
                for &e in self.extra.iter() {
                    if e != 0 && e <= i && e <= WIN && self.buf[i] == self.buf[i - e] {
                        let mut l = 0;
                        while l < lim && self.buf[i - e + l] == self.buf[i + l] {
                            l += 1;
                        }
                        if l > best_len {
                            best_len = l;
                            best_d = e;
                        }
                    }
                }
            }
            if i + 2 < end && best_len < (end - i).min(258) {
                let h = h3(&self.buf, i);
                let mut c = self.prev[i];
                let mut cnt = self.depth;
                let lim = (end - i).min(258);
                while c >= 0 && cnt > 0 {
                    let cp = c as usize;
                    if i - cp > WIN {
                        break;
                    }
                    if best_len < lim && self.buf[cp + best_len] == self.buf[i + best_len] {
                        let mut l = 0;
                        while l < lim && self.buf[cp + l] == self.buf[i + l] {
                            l += 1;
                        }
                        if l > best_len {
                            best_len = l;
                            best_d = i - cp;
                            if l == lim {
                                break;
                            }
                        }
                    }
                    c = self.prev[cp];
                    cnt -= 1;
                }
                let _ = h;
            }
            if best_len >= 3 && {
                // take the match only when it is cheaper than its bytes as literals
                let ls = t.len_sym[best_len] as usize;
                let mc = self.llc[ls] + self.dcc[crate::deflate::dist_code(best_d)];
                let mut lc = 0f32;
                for q in 0..best_len.min(8) {
                    lc += self.llc[self.buf[i + q] as usize];
                }
                !self.lit_check || best_len > 8 || mc < lc
            } {
                let ls = t.len_sym[best_len] as usize;
                let dcd = crate::deflate::dist_code(best_d);
                cost += (self.llc[ls] + self.dcc[dcd]) as f64;
                if commit {
                    self.ll[ls] += 1.0;
                    self.dc[dcd] += 1.0;
                }
                i += best_len;
            } else {
                let b = self.buf[i] as usize;
                cost += self.llc[b] as f64;
                if commit {
                    self.ll[b] += 1.0;
                }
                i += 1;
            }
        }
        if commit {
            // insert the remaining hashable positions
            while ins + 2 < end {
                let h = h3(&self.buf, ins);
                self.prev[ins] = self.head[h];
                self.head[h] = ins as i32;
                ins += 1;
            }
            self.len = end;
        } else {
            for &(h, old) in self.undo.iter().rev() {
                self.head[h as usize] = old;
            }
        }
        cost
    }
}

/// The plan minimising the rows' costs (cost[t][y]) plus `switch` for every change of filter between rows.
pub fn viterbi(cost: &[Vec<f64>], h: usize, switch: f64) -> Vec<u8> {
    let nt = cost.len();
    let mut acc = vec![0f64; nt];
    let mut from = vec![vec![0u8; nt]; h];
    for t in 0..nt {
        acc[t] = cost[t][0];
    }
    for y in 1..h {
        let (bt, bv) = (0..nt).map(|t| (t, acc[t])).fold((0, f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a });
        let mut next = vec![0f64; nt];
        for t in 0..nt {
            let stay = acc[t];
            let jump = bv + switch;
            if stay <= jump {
                next[t] = stay + cost[t][y];
                from[y][t] = t as u8;
            } else {
                next[t] = jump + cost[t][y];
                from[y][t] = bt as u8;
            }
        }
        acc = next;
    }
    let mut t = (0..nt).fold(0, |a, b| if acc[b] < acc[a] { b } else { a });
    let mut plan = vec![0u8; h];
    for y in (0..h).rev() {
        plan[y] = t as u8;
        t = from[y][t] as usize;
    }
    plan
}

/// Improve a plan strip by strip: each strip of `rows` rows tries every other filter, priced over a window of the
/// stream around it (32 KiB of history before, `after` bytes after) with fixed symbol costs; the cheapest is kept.
pub fn refine(samples: &[u8], w: usize, h: usize, bpp: usize, plan: &mut Vec<u8>, rows: usize, passes: usize, depth: u32, after: usize, est: &mut crate::est::Est) {
    let stride = w * bpp;
    let rowlen = stride + 1;
    let zero = vec![0u8; stride];
    let mut raw = apply(samples, w, h, bpp, plan);
    let extra = [bpp, rowlen];
    // filtered rows for every filter, cached
    let mut alt: Vec<Vec<u8>> = (0..5u8).map(|t| apply(samples, w, h, bpp, &vec![t; h])).collect();
    let _ = &mut alt;
    let _ = &zero;
    for _ in 0..passes {
        est.parse(&raw, extra, 16);
        let costs = crate::est::Costs::from_syms(&est.syms);
        let mut changed = false;
        let mut y0 = 0;
        while y0 < h {
            let y1 = (y0 + rows).min(h);
            let ps = y0 * rowlen;
            let pe = y1 * rowlen;
            let ws = ps.saturating_sub(32768);
            let we = (pe + after).min(raw.len());
            let cur = plan[y0];
            let mut best = est.window(&raw, ws, ps, we, extra, depth, &costs);
            let mut bt = cur;
            for t in 0..5u8 {
                if t == cur {
                    continue;
                }
                raw[ps..pe].copy_from_slice(&alt[t as usize][ps..pe]);
                let c = est.window(&raw, ws, ps, we, extra, depth, &costs);
                if c < best {
                    best = c;
                    bt = t;
                }
            }
            raw[ps..pe].copy_from_slice(&alt[bt as usize][ps..pe]);
            if bt != cur {
                changed = true;
                for y in y0..y1 {
                    plan[y] = bt;
                }
            }
            y0 = y1;
        }
        if !changed {
            break;
        }
    }
}
