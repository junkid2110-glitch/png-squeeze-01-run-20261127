// Huffman code lengths (length-limited, by package-merge), canonical codes, and the dynamic block header of deflate.

/// Code lengths for `freqs`, none longer than `maxbits`, written to `out` (0 for an unused symbol). Optimal for the
/// limit (package-merge). A single used symbol gets length 1.
pub fn lengths(freqs: &[u32], maxbits: usize, out: &mut [u8]) {
    for o in out.iter_mut() {
        *o = 0;
    }
    let mut leaves: Vec<(u64, u16)> = Vec::with_capacity(freqs.len());
    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 {
            leaves.push((f as u64, s as u16));
        }
    }
    let n = leaves.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out[leaves[0].1 as usize] = 1;
        return;
    }
    leaves.sort_unstable();
    if n == 2 {
        out[leaves[0].1 as usize] = 1;
        out[leaves[1].1 as usize] = 1;
        return;
    }
    // lists[k]: weights of level k's merged list, and whether each item is a leaf.
    let mut prev_w: Vec<u64> = leaves.iter().map(|l| l.0).collect();
    let mut prev_leaf: Vec<bool> = vec![true; n];
    let mut levels_leaf: Vec<Vec<bool>> = Vec::with_capacity(maxbits);
    levels_leaf.push(prev_leaf.clone());
    for _ in 1..maxbits {
        let packages = prev_w.len() / 2;
        let mut w = Vec::with_capacity(n + packages);
        let mut lf = Vec::with_capacity(n + packages);
        let (mut i, mut j) = (0usize, 0usize);
        while i < n || j < packages {
            let take_leaf = if j >= packages {
                true
            } else if i >= n {
                false
            } else {
                leaves[i].0 <= prev_w[2 * j] + prev_w[2 * j + 1]
            };
            if take_leaf {
                w.push(leaves[i].0);
                lf.push(true);
                i += 1;
            } else {
                w.push(prev_w[2 * j] + prev_w[2 * j + 1]);
                lf.push(false);
                j += 1;
            }
        }
        prev_w = w;
        prev_leaf = lf;
        levels_leaf.push(prev_leaf.clone());
    }
    // Walk down from the top level: the first m items there, m = 2n - 2.
    let mut m = 2 * n - 2;
    let mut counts = vec![0u8; n];
    for k in (0..maxbits).rev() {
        let lf = &levels_leaf[k];
        let mut leaves_taken = 0usize;
        let mut packs = 0usize;
        for t in 0..m.min(lf.len()) {
            if lf[t] {
                leaves_taken += 1;
            } else {
                packs += 1;
            }
        }
        for c in counts.iter_mut().take(leaves_taken) {
            *c += 1;
        }
        m = 2 * packs;
        if m == 0 {
            break;
        }
    }
    for (i, l) in leaves.iter().enumerate() {
        out[l.1 as usize] = counts[i];
    }
}

/// Canonical codes (bit-reversed, ready to write LSB first) for `lens`.
pub fn codes(lens: &[u8], out: &mut [u16]) {
    let mut bl_count = [0u16; 16];
    for &l in lens {
        bl_count[l as usize] += 1;
    }
    bl_count[0] = 0;
    let mut next = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..16 {
        code = (code + bl_count[bits - 1]) << 1;
        next[bits] = code;
    }
    for (s, &l) in lens.iter().enumerate() {
        if l != 0 {
            let c = next[l as usize];
            next[l as usize] += 1;
            // reverse l bits
            let mut r = 0u16;
            for b in 0..l {
                r |= ((c >> b) & 1) << (l - 1 - b);
            }
            out[s] = r;
        } else {
            out[s] = 0;
        }
    }
}

pub const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// A dynamic header's encoding: the run-length tokens of the concatenated lengths (symbol, extra value) and the code
/// length code's lengths, with HLIT, HDIST and HCLEN.
pub struct Header {
    pub hlit: usize,
    pub hdist: usize,
    pub hclen: usize,
    pub tokens: Vec<(u8, u8)>,
    pub cl_lens: [u8; 19],
    pub bits: u64,
}

fn rle_tokens(lens: &[u8], use16: bool, use17: bool, use18: bool, tokens: &mut Vec<(u8, u8)>) {
    tokens.clear();
    let n = lens.len();
    let mut i = 0;
    while i < n {
        let v = lens[i];
        let mut run = 1;
        while i + run < n && lens[i + run] == v {
            run += 1;
        }
        let mut left = run;
        if v == 0 && (use17 || use18) {
            while left >= 3 {
                if use18 && left >= 11 {
                    let r = left.min(138);
                    tokens.push((18, (r - 11) as u8));
                    left -= r;
                } else if use17 && left >= 3 {
                    let r = left.min(10);
                    tokens.push((17, (r - 3) as u8));
                    left -= r;
                } else if use18 && left >= 11 {
                    unreachable!()
                } else {
                    break;
                }
            }
            for _ in 0..left {
                tokens.push((0, 0));
            }
        } else if use16 && left >= 4 {
            tokens.push((v, 0));
            left -= 1;
            while left >= 3 {
                let r = left.min(6);
                tokens.push((16, (r - 3) as u8));
                left -= r;
            }
            for _ in 0..left {
                tokens.push((v, 0));
            }
        } else {
            for _ in 0..left {
                tokens.push((v, 0));
            }
        }
        i += run;
    }
}

/// The smallest dynamic header for the given litlen (at least 257 entries meaningful) and dist lengths.
pub fn header(ll: &[u8], dl: &[u8]) -> Header {
    let mut hlit = 286;
    while hlit > 257 && ll[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = 30;
    while hdist > 1 && dl[hdist - 1] == 0 {
        hdist -= 1;
    }
    let mut all = Vec::with_capacity(hlit + hdist);
    all.extend_from_slice(&ll[..hlit]);
    all.extend_from_slice(&dl[..hdist]);
    let mut best: Option<Header> = None;
    let mut tokens = Vec::with_capacity(all.len());
    for combo in 0..8 {
        let (u16_, u17, u18) = (combo & 1 != 0, combo & 2 != 0, combo & 4 != 0);
        rle_tokens(&all, u16_, u17, u18, &mut tokens);
        let mut freqs = [0u32; 19];
        for &(s, _) in tokens.iter() {
            freqs[s as usize] += 1;
        }
        let mut cl = [0u8; 19];
        lengths(&freqs, 7, &mut cl);
        let mut hclen = 19;
        while hclen > 4 && cl[CL_ORDER[hclen - 1]] == 0 {
            hclen -= 1;
        }
        let mut bits: u64 = 14 + 3 * hclen as u64;
        for &(s, _) in tokens.iter() {
            bits += cl[s as usize] as u64;
            bits += match s {
                16 => 2,
                17 => 3,
                18 => 7,
                _ => 0,
            };
        }
        if best.as_ref().map_or(true, |b| bits < b.bits) {
            best = Some(Header { hlit, hdist, hclen, tokens: tokens.clone(), cl_lens: cl, bits });
        }
    }
    best.unwrap()
}

/// Bits of the header alone (cheaper path when only the size is needed).
pub fn header_bits(ll: &[u8], dl: &[u8]) -> u64 {
    header(ll, dl).bits
}

/// Huffman code lengths by the classic two-queue method (sorted leaves, merged nodes in order); lengths over
/// `maxbits` fall back to package-merge. Same result quality as `lengths` when no length exceeds the limit.
pub fn lengths_fast(freqs: &[u32], maxbits: usize, out: &mut [u8]) {
    let mut leaves: [(u32, u16); 320] = [(0, 0); 320];
    let mut n = 0usize;
    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 {
            leaves[n] = (f, s as u16);
            n += 1;
        }
    }
    for o in out.iter_mut() {
        *o = 0;
    }
    if n == 0 {
        return;
    }
    if n <= 2 {
        for l in &leaves[..n] {
            out[l.1 as usize] = 1;
        }
        return;
    }
    let leaves = &mut leaves[..n];
    leaves.sort_unstable();
    // nodes: weight and parent index; leaves 0..n, internal n..2n-1
    let mut w = [0u64; 640];
    let mut parent = [0u16; 640];
    for i in 0..n {
        w[i] = leaves[i].0 as u64;
    }
    let (mut li, mut ni, mut next) = (0usize, n, n);
    for _ in 0..n - 1 {
        let mut pick = || {
            if li < n && (ni >= next || w[li] <= w[ni]) {
                li += 1;
                li - 1
            } else {
                ni += 1;
                ni - 1
            }
        };
        let a = pick();
        let b = pick();
        w[next] = w[a] + w[b];
        parent[a] = next as u16;
        parent[b] = next as u16;
        next += 1;
    }
    // depths: root is next-1
    let mut depth = [0u8; 640];
    let root = next - 1;
    let mut over = false;
    for i in (0..root).rev() {
        depth[i] = depth[parent[i] as usize] + 1;
        if i < n && depth[i] as usize > maxbits {
            over = true;
        }
    }
    if over {
        lengths(freqs, maxbits, out);
        return;
    }
    for i in 0..n {
        out[leaves[i].1 as usize] = depth[i];
    }
}

/// Header bits with every run-length code in use (one tokenisation, exact for it).
pub fn header_bits_one(ll: &[u8], dl: &[u8]) -> u64 {
    let mut hlit = 286;
    while hlit > 257 && ll[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = 30;
    while hdist > 1 && dl[hdist - 1] == 0 {
        hdist -= 1;
    }
    let mut all = [0u8; 316];
    all[..hlit].copy_from_slice(&ll[..hlit]);
    all[hlit..hlit + hdist].copy_from_slice(&dl[..hdist]);
    let mut tokens = Vec::with_capacity(hlit + hdist);
    rle_tokens(&all[..hlit + hdist], true, true, true, &mut tokens);
    let mut freqs = [0u32; 19];
    for &(s, _) in tokens.iter() {
        freqs[s as usize] += 1;
    }
    let mut cl = [0u8; 19];
    lengths_fast(&freqs, 7, &mut cl);
    let mut hclen = 19;
    while hclen > 4 && cl[CL_ORDER[hclen - 1]] == 0 {
        hclen -= 1;
    }
    let mut bits: u64 = 14 + 3 * hclen as u64;
    for &(s, _) in tokens.iter() {
        bits += cl[s as usize] as u64 + match s {
            16 => 2,
            17 => 3,
            18 => 7,
            _ => 0,
        };
    }
    bits
}

/// Counts smoothed so their Huffman lengths come in runs the header's run-length codes write cheaply (zopfli's
/// idea): stretches of similar counts are set to their mean, long runs of equal counts are left alone.
pub fn rle_friendly(counts: &[u32]) -> Vec<u32> {
    let mut c = counts.to_vec();
    let mut length = c.len();
    while length > 0 && c[length - 1] == 0 {
        length -= 1;
    }
    if length == 0 {
        return c;
    }
    let mut good = vec![false; length];
    let mut symbol = c[0];
    let mut stride = 0usize;
    for i in 0..=length {
        if i == length || c[i] != symbol {
            if (symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7) {
                for k in 0..stride {
                    good[i - k - 1] = true;
                }
            }
            stride = 1;
            if i != length {
                symbol = c[i];
            }
        } else {
            stride += 1;
        }
    }
    let mut stride = 0usize;
    let mut limit = c[0] as i64;
    let mut sum = 0u64;
    for i in 0..=length {
        if i == length || good[i] || (c[i] as i64 - limit).abs() >= 4 {
            if stride >= 4 || (stride >= 3 && sum == 0) {
                let mut count = ((sum + stride as u64 / 2) / stride as u64) as u32;
                if count < 1 {
                    count = 1;
                }
                if sum == 0 {
                    count = 0;
                }
                for k in 0..stride {
                    c[i - k - 1] = count;
                }
            }
            stride = 0;
            sum = 0;
            if i + 3 < length {
                limit = (c[i] as i64 + c[i + 1] as i64 + c[i + 2] as i64 + c[i + 3] as i64 + 2) / 4;
            } else if i < length {
                limit = c[i] as i64;
            } else {
                limit = 0;
            }
        }
        stride += 1;
        if i != length {
            sum += c[i] as u64;
        }
    }
    c
}

/// The cheapest run-length tokenisation of `lens` under code-length-code costs `cl` (bits per symbol; extra bits
/// included), by dynamic programming. Code 16 repeats the previous length 3 to 6 times, 17 writes 3 to 10 zeros, 18
/// writes 11 to 138 zeros.
fn tokens_dp(lens: &[u8], cl: &[u32; 19], out: &mut Vec<(u8, u8)>) {
    let n = lens.len();
    let inf = u32::MAX / 2;
    let mut best = vec![inf; n + 1];
    let mut from = vec![(0u8, 0u8, 0usize); n + 1];
    best[0] = 0;
    for i in 0..n {
        if best[i] >= inf {
            continue;
        }
        let b = best[i];
        let v = lens[i];
        // a single length
        let c = b + cl[v as usize];
        if c < best[i + 1] {
            best[i + 1] = c;
            from[i + 1] = (v, 0, i);
        }
        // run of v starting here
        let mut run = 1;
        while i + run < n && lens[i + run] == v && run < 138 {
            run += 1;
        }
        if v == 0 {
            for r in 3..=run.min(10) {
                let c = b + cl[17] + 3;
                if c < best[i + r] {
                    best[i + r] = c;
                    from[i + r] = (17, (r - 3) as u8, i);
                }
            }
            for r in 11..=run.min(138) {
                let c = b + cl[18] + 7;
                if c < best[i + r] {
                    best[i + r] = c;
                    from[i + r] = (18, (r - 11) as u8, i);
                }
            }
        } else if i > 0 && lens[i - 1] == v {
            for r in 3..=run.min(6) {
                let c = b + cl[16] + 2;
                if c < best[i + r] {
                    best[i + r] = c;
                    from[i + r] = (16, (r - 3) as u8, i);
                }
            }
        }
        if v == 0 && i > 0 && lens[i - 1] == 0 {
            for r in 3..=run.min(6) {
                let c = b + cl[16] + 2;
                if c < best[i + r] {
                    best[i + r] = c;
                    from[i + r] = (16, (r - 3) as u8, i);
                }
            }
        }
    }
    out.clear();
    let mut k = n;
    while k > 0 {
        let (s, x, p) = from[k];
        out.push((s, x));
        k = p;
    }
    out.reverse();
}

/// A header at least as small as `header`'s: its best greedy tokenisation, then exact tokenisations against the code
/// length code each one implies, kept while they shrink.
pub fn header_best(ll: &[u8], dl: &[u8]) -> Header {
    let mut best = header(ll, dl);
    let (hlit, hdist) = (best.hlit, best.hdist);
    let mut all = Vec::with_capacity(hlit + hdist);
    all.extend_from_slice(&ll[..hlit]);
    all.extend_from_slice(&dl[..hdist]);
    let mut tokens = Vec::new();
    for _ in 0..4 {
        let mut cost = [0u32; 19];
        for s in 0..19 {
            cost[s] = if best.cl_lens[s] == 0 { 9 } else { best.cl_lens[s] as u32 };
        }
        tokens_dp(&all, &cost, &mut tokens);
        let mut freqs = [0u32; 19];
        for &(s, _) in tokens.iter() {
            freqs[s as usize] += 1;
        }
        let mut cl = [0u8; 19];
        lengths(&freqs, 7, &mut cl);
        let mut hclen = 19;
        while hclen > 4 && cl[CL_ORDER[hclen - 1]] == 0 {
            hclen -= 1;
        }
        let mut bits: u64 = 14 + 3 * hclen as u64;
        for &(s, _) in tokens.iter() {
            bits += cl[s as usize] as u64 + match s {
                16 => 2,
                17 => 3,
                18 => 7,
                _ => 0,
            };
        }
        if bits < best.bits {
            best = Header { hlit, hdist, hclen, tokens: tokens.clone(), cl_lens: cl, bits };
        } else {
            break;
        }
    }
    best
}
