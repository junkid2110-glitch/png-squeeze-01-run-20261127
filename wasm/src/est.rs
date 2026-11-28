// A fast size estimate: a lazy hash-chain parse (zlib-like, plus the image's own 2D distances), priced with Huffman
// codes built per strip of rows. Used to cost each row under each filter and to rank whole filter plans before the
// optimal parse runs on the winner.

use crate::deflate::{dist_code, Sym, T};
use crate::huff;

const HB: u32 = 16;
const HS: usize = 1 << HB;
const WIN: usize = 32767;
const NIL: u32 = u32::MAX;

pub struct Est {
    head: Vec<u32>,
    prev: Vec<u32>,
    pub syms: Vec<Sym>,
}

#[inline(always)]
fn h3(b: &[u8], i: usize) -> usize {
    let v = (b[i] as u32) | ((b[i + 1] as u32) << 8) | ((b[i + 2] as u32) << 16);
    (v.wrapping_mul(0x9E3779B1) >> (32 - HB)) as usize
}

impl Est {
    pub fn new() -> Est {
        Est { head: Vec::new(), prev: Vec::new(), syms: Vec::new() }
    }

    /// Parse d lazily: chains of `depth`, matches also tried at the `extra` distances.
    pub fn parse(&mut self, d: &[u8], extra: [usize; 2], depth: u32) {
        let n = d.len();
        self.head.clear();
        self.head.resize(HS, NIL);
        if self.prev.len() < n {
            self.prev.resize(n, NIL);
        }
        self.syms.clear();
        let head = &mut self.head;
        let prev = &mut self.prev;
        let out = &mut self.syms;
        let insert = |head: &mut Vec<u32>, prev: &mut Vec<u32>, i: usize| {
            if i + 2 < n {
                let h = h3(d, i);
                prev[i] = head[h];
                head[h] = i as u32;
            }
        };
        let find = |prev: &Vec<u32>, i: usize| -> (usize, usize) {
            if i + 3 > n {
                return (0, 0);
            }
            let lim = (n - i).min(258);
            let mut bl = 2usize;
            let mut bd = 0usize;
            for &e in extra.iter() {
                if e != 0 && e <= i && e <= WIN && d[i] == d[i - e] {
                    let mut l = 0;
                    while l < lim && d[i - e + l] == d[i + l] {
                        l += 1;
                    }
                    if l > bl {
                        bl = l;
                        bd = e;
                    }
                }
            }
            if bl >= lim {
                return (bl, bd);
            }
            let mut c = prev[i];
            let mut cnt = depth;
            while c != NIL && cnt > 0 {
                let cp = c as usize;
                if i - cp > WIN {
                    break;
                }
                if d[cp + bl] == d[i + bl] && d[cp] == d[i] {
                    let mut l = 0;
                    while l < lim && d[cp + l] == d[i + l] {
                        l += 1;
                    }
                    if l > bl {
                        bl = l;
                        bd = i - cp;
                        if l >= lim {
                            break;
                        }
                    }
                }
                c = prev[cp];
                cnt -= 1;
            }
            if bd == 0 {
                (0, 0)
            } else {
                (bl, bd)
            }
        };
        let mut i = 0usize;
        let mut have = false;
        let (mut pl, mut pd) = (0usize, 0usize);
        while i < n {
            insert(head, prev, i);
            let (l, dd) = find(prev, i);
            if have {
                if l > pl {
                    out.push(Sym { litlen: d[i - 1] as u16, dist: 0 });
                    pl = l;
                    pd = dd;
                    i += 1;
                    continue;
                }
                out.push(Sym { litlen: pl as u16, dist: pd as u16 });
                let end = i - 1 + pl;
                for j in i + 1..end {
                    insert(head, prev, j);
                }
                i = end;
                have = false;
                continue;
            }
            if l >= 3 {
                if l >= 64 {
                    out.push(Sym { litlen: l as u16, dist: dd as u16 });
                    for j in i + 1..i + l {
                        insert(head, prev, j);
                    }
                    i += l;
                    continue;
                }
                have = true;
                pl = l;
                pd = dd;
                i += 1;
                continue;
            }
            out.push(Sym { litlen: d[i] as u16, dist: 0 });
            i += 1;
        }
        if have {
            out.push(Sym { litlen: pl as u16, dist: pd as u16 });
        }
    }
}

/// Cost the parsed symbols: per row (rows of `rowlen` bytes) with codes built per strip of `strip` rows; returns the
/// per-row bits and the total (headers included).
pub fn price(syms: &[Sym], rowlen: usize, nrows: usize, strip: usize, rows_out: Option<&mut Vec<f64>>) -> f64 {
    let mut rows_out = rows_out;
    if let Some(r) = rows_out.as_deref_mut() {
        r.clear();
        r.resize(nrows, 0.0);
    }
    let mut total = 0f64;
    let mut k = 0usize;
    let mut pos = 0usize;
    let mut s0 = 0usize;
    while s0 < nrows {
        let s1 = (s0 + strip).min(nrows);
        let end_pos = s1 * rowlen;
        // symbols starting before end_pos belong to this strip
        let kstart = k;
        let mut p = pos;
        while k < syms.len() && p < end_pos {
            let s = syms[k];
            p += if s.dist == 0 { 1 } else { s.litlen as usize };
            k += 1;
        }
        let blk = &syms[kstart..k];
        let mut ll = [0u32; 286];
        let mut dc = [0u32; 30];
        for s in blk {
            if s.dist == 0 {
                ll[s.litlen as usize] += 1;
            } else {
                ll[T.len_sym[s.litlen as usize] as usize] += 1;
                dc[dist_code(s.dist as usize)] += 1;
            }
        }
        ll[256] += 1;
        let mut lll = [0u8; 286];
        let mut dl = [0u8; 30];
        huff::lengths(&ll, 15, &mut lll);
        huff::lengths(&dc, 15, &mut dl);
        total += huff::header_bits(&lll, &dl) as f64 + 3.0;
        let mut q = pos;
        for s in blk {
            let (len, bits) = if s.dist == 0 {
                (1usize, lll[s.litlen as usize] as f64)
            } else {
                let l = s.litlen as usize;
                let ls = T.len_sym[l] as usize;
                let dcd = dist_code(s.dist as usize);
                (l, (lll[ls] + T.len_extra[l] + dl[dcd] + T.dist_ebits[dcd]) as f64)
            };
            total += bits;
            if let Some(r) = rows_out.as_deref_mut() {
                let per = bits / len as f64;
                let mut a = q;
                let e = q + len;
                while a < e {
                    let row = a / rowlen;
                    let re = ((row + 1) * rowlen).min(e);
                    r[row.min(nrows - 1)] += per * (re - a) as f64;
                    a = re;
                }
            }
            q += len;
        }
        pos = p;
        s0 = s1;
    }
    total
}
