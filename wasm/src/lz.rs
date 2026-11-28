// Match finding for deflate: a binary-tree match finder (each position's tree of earlier positions sharing its hash,
// ordered by their strings, newest at the root) that lists, for every position, the matches of rising length at the
// nearest distance found for each, plus the image's own 2D distances (the pixel to the left, the row above) as extra
// candidates, and long runs ("streaks") of one distance collapsed to a single choice per position.

pub const WSIZE: usize = 32768;
const WMASK: usize = WSIZE - 1;
pub const MAX_LEN: usize = 258;
const HBITS: u32 = 20;
const HSIZE: usize = 1 << HBITS;
const NIL: u32 = u32::MAX;

/// A match packed as (len << 16) | (dist - 1), with flags.
pub const F_SPECIAL: u32 = 1 << 31; // enumerate every length 3..=len at this distance
pub const F_EXACT: u32 = 1 << 30; // only this exact length (streak)
pub const LEN_MASK: u32 = 0x1ff;

#[inline(always)]
pub fn pack(len: usize, dist: usize) -> u32 {
    ((len as u32) << 16) | (dist as u32 - 1)
}
#[inline(always)]
pub fn plen(p: u32) -> usize {
    ((p >> 16) & LEN_MASK) as usize
}
#[inline(always)]
pub fn pdist(p: u32) -> usize {
    (p & 0xffff) as usize + 1
}

pub struct Matches {
    /// offsets[i]..offsets[i+1] index `pairs` for position i (relative to the block start).
    pub offsets: Vec<u32>,
    pub pairs: Vec<u32>,
}

struct Tree {
    head: Vec<u32>,
    son: Vec<u32>,
}

impl Tree {
    fn new() -> Tree {
        Tree { head: vec![NIL; HSIZE], son: vec![NIL; 2 * WSIZE] }
    }
}

#[inline(always)]
fn hash3(d: &[u8], i: usize) -> usize {
    let v = (d[i] as u32) | ((d[i + 1] as u32) << 8) | ((d[i + 2] as u32) << 16);
    (v.wrapping_mul(0x9E3779B1) >> (32 - HBITS)) as usize
}

#[inline(always)]
fn match_len(d: &[u8], a: usize, b: usize, start: usize, limit: usize) -> usize {
    let mut l = start;
    while l < limit && d[a + l] == d[b + l] {
        l += 1;
    }
    l
}

/// Insert position `pos` into the tree and, when `out` is given, push the matches found (rising length, rising distance).
/// Returns the longest length found.
#[inline(always)]
fn bt(t: &mut Tree, d: &[u8], pos: usize, limit: usize, depth: u32, out: Option<&mut Vec<u32>>, alts: Option<&mut [(u16, u16); 30]>) -> (usize, usize) {
    let mut alts = alts;
    let h = hash3(d, pos);
    let mut cur = t.head[h];
    t.head[h] = pos as u32;
    let cyc = pos & WMASK;
    let mut ptr0 = (cyc << 1) + 1; // right child slot (greater)
    let mut ptr1 = cyc << 1; // left child slot (smaller)
    let mut len0 = 0usize;
    let mut len1 = 0usize;
    let mut best = 2usize;
    let mut best_dist = 0usize;
    let mut cnt = depth;
    let mut out = out;
    loop {
        if cur == NIL || pos <= cur as usize || pos - cur as usize >= WSIZE || cnt == 0 {
            t.son[ptr0] = NIL;
            t.son[ptr1] = NIL;
            break;
        }
        cnt -= 1;
        let c = cur as usize;
        let delta = pos - c;
        let pair = (c & WMASK) << 1;
        let mut len = len0.min(len1);
        if d[c + len] == d[pos + len] {
            len = match_len(d, c, pos, len + 1, limit);
            if let Some(a) = alts.as_deref_mut() {
                if len >= 3 {
                    let code = crate::deflate::dist_code(delta);
                    if len as u16 > a[code].0 {
                        a[code] = (len as u16, delta as u16);
                    }
                }
            }
            if len > best {
                best = len;
                best_dist = delta;
                if let Some(o) = out.as_deref_mut() {
                    o.push(pack(len, delta));
                }
                if len >= limit {
                    t.son[ptr1] = t.son[pair];
                    t.son[ptr0] = t.son[pair + 1];
                    break;
                }
            }
        }
        if len >= limit {
            // equal up to the limit without being longer than best: splice as above
            t.son[ptr1] = t.son[pair];
            t.son[ptr0] = t.son[pair + 1];
            break;
        }
        if d[c + len] < d[pos + len] {
            t.son[ptr1] = cur;
            ptr1 = pair + 1;
            cur = t.son[ptr1];
            len1 = len;
        } else {
            t.son[ptr0] = cur;
            ptr0 = pair;
            cur = t.son[ptr0];
            len0 = len;
        }
    }
    (best, best_dist)
}

/// Order a position's matches longest first (nearest first among equals) and tag each with its distance code
/// (bits 25..30), so the parser needs neither a sort nor the code lookup.
#[inline(always)]
fn finish(pairs: &mut Vec<u32>, base: usize) {
    let s = &mut pairs[base..];
    for x in 1..s.len() {
        let mut y = x;
        while y > 0 && (plen(s[y - 1]), u32::MAX - pdist(s[y - 1]) as u32) < (plen(s[y]), u32::MAX - pdist(s[y]) as u32) {
            s.swap(y - 1, y);
            y -= 1;
        }
    }
    for q in s.iter_mut() {
        *q = (*q & !(31 << 25)) | ((crate::deflate::dist_code(pdist(*q)) as u32) << 25);
    }
}

#[inline(always)]
pub fn pcode(p: u32) -> usize {
    ((p >> 25) & 31) as usize
}

/// Settings of the match finder.
#[derive(Clone, Copy)]
pub struct MfParams {
    pub depth: u32,
    /// Extra distances tried at every position (0 = unused): the left pixel and the row above, for instance.
    pub extra: [usize; 6],
    /// Positions whose run at distance 1 or an extra distance goes on for at least this many bytes are "deep": no
    /// tree search there, only the full-length matches at those distances (0 = off).
    pub deep: usize,
    /// Whether deep positions are still inserted into the tree.
    pub deep_insert: bool,
    /// Also list the longest match the walk saw at each distance code.
    pub alt_codes: bool,
}

/// Find matches for every position of data[start..end) (earlier bytes from max(0, start - WSIZE) serve as history).
pub fn find(d: &[u8], start: usize, end: usize, p: &MfParams) -> Matches {
    let mut t = Tree::new();
    let hist = start.saturating_sub(WSIZE);
    // Prime the tree with the history.
    let mut i = hist;
    while i < start {
        let limit = (end - i).min(MAX_LEN);
        if limit >= 3 {
            bt(&mut t, d, i, limit, p.depth, None, None);
        }
        i += 1;
    }
    let n = end - start;
    // Run lengths (capped) at the deep distances, from each position forward.
    let mut dd: Vec<usize> = vec![1];
    for &e in p.extra[..2].iter() {
        if e != 0 && !dd.contains(&e) && e < WSIZE {
            dd.push(e);
        }
    }
    let runs: Vec<Vec<u16>> = if p.deep > 0 {
        dd.iter()
            .map(|&dist| {
                let mut r = vec![0u16; n + 1];
                let mut j = end;
                while j > start {
                    j -= 1;
                    if j >= dist && d[j] == d[j - dist] {
                        r[j - start] = r[j - start + 1].saturating_add(1);
                    }
                }
                r
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut offsets = Vec::with_capacity(n + 1);
    let mut pairs: Vec<u32> = Vec::with_capacity(n * 2);
    let mut i = start;
    offsets.push(0);
    while i < end {
        let limit = (end - i).min(MAX_LEN);
        if limit < 3 {
            offsets.push(pairs.len() as u32);
            i += 1;
            continue;
        }
        if p.deep > 0 && limit == MAX_LEN {
            let k = i - start;
            let mut deep = false;
            for r in runs.iter() {
                if r[k] as usize >= p.deep {
                    deep = true;
                }
            }
            if deep {
                let b0 = pairs.len();
                for (q, r) in runs.iter().enumerate() {
                    if r[k] as usize >= MAX_LEN {
                        pairs.push(pack(MAX_LEN, dd[q]) | F_EXACT);
                    }
                }
                finish(&mut pairs, b0);
                offsets.push(pairs.len() as u32);
                if p.deep_insert {
                    bt(&mut t, d, i, limit, p.depth, None, None);
                }
                i += 1;
                continue;
            }
        }
        let base = pairs.len();
        let mut alts = [(0u16, 0u16); 30];
        bt(&mut t, d, i, limit, p.depth, Some(&mut pairs), if p.alt_codes { Some(&mut alts) } else { None });
        // Keep at most 40 tree matches: the 8 shortest and the 32 longest (6 longest once the lists grow large, so
        // memory stays bounded on any image).
        let cap = if pairs.len() > 30_000_000 { 6 } else { 40 };
        if pairs.len() - base > cap {
            let cnt = pairs.len() - base;
            let keep_short = if cap == 40 { 8 } else { 0 };
            pairs.copy_within(base + cnt - (cap - keep_short).., base + keep_short);
            pairs.truncate(base + cap);
        }
        if p.alt_codes {
            // the longest match seen at each distance code that the tree's list does not already cover
            for code in 0..30 {
                let (l, dd) = alts[code];
                if l < 3 {
                    continue;
                }
                let mut dup = false;
                for &q in &pairs[base..] {
                    if plen(q) >= l as usize && crate::deflate::dist_code(pdist(q)) == code {
                        dup = true;
                        break;
                    }
                }
                if !dup {
                    pairs.push(pack(l as usize, dd as usize) | F_SPECIAL);
                }
            }
        }
        // Extra 2D distances.
        for &ed in p.extra.iter() {
            if ed == 0 || ed > i || ed >= WSIZE {
                continue;
            }
            if d[i] != d[i - ed] {
                continue;
            }
            let l = match_len(d, i - ed, i, 0, limit);
            if l < 3 {
                continue;
            }
            // Skip when the tree already gave this distance with this length or longer.
            let mut dup = false;
            for &q in &pairs[base..] {
                if pdist(q) == ed && plen(q) >= l {
                    dup = true;
                    break;
                }
            }
            if !dup {
                pairs.push(pack(l, ed) | F_SPECIAL);
            }
        }
        finish(&mut pairs, base);
        offsets.push(pairs.len() as u32);
        i += 1;
    }
    Matches { offsets, pairs }
}
