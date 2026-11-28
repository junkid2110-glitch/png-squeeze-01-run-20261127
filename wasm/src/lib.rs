// squeeze: a lossless PNG re-encoder for screenshots, compiled to WebAssembly and driven by main.ts.
// compress(rgba, w, h, effort) picks the colour form and per-row filters, then deflates the winner by optimal parsing.

mod deflate;
mod est;
mod filter;
mod huff;
mod lz;
mod png;

use deflate::Params;
use lz::MfParams;

#[link(wasm_import_module = "env")]
extern "C" {
    /// Progress notes for local benchmarking (main.ts ignores them).
    fn note(tag: u32, a: u32, b: u32);
}

pub(crate) fn dbg(tag: u32, a: u32, b: u32) {
    unsafe { note(tag, a, b) }
}

static mut RESULT: Vec<u8> = Vec::new();

/// Tunables (defaults used by the entry; the local bench may override them with set_param).
static mut PARAMS: [u32; 32] = [
    512, // 0: tree depth, 1 byte per pixel
    512, // 1: tree depth, more bytes per pixel
    280, // 2: deep-run threshold
    30,  // 3: block iterations
    3,   // 4: patience
    1,   // 5: rounds
    0,   // 6: second final when the runner-up is within this many per mille (0 = never)
    0,   // 7: extra 2D distance set
    0,   // 8: kicks
    1,   // 9: hysteresis brute plans
    2,   // 10: basins
    0,   // 11: split mode
    128, // 12: ranking estimate chain depth
    720, // 13: ranking estimate strip rows (720 = one code for the image)
    0,   // 14: no fixed blocks (debug)
    1,   // 15: whole-stream passes before the first split
    1,   // 16: exact-length passes after each block's iterations
    0,   // 17: second final only for images lighter than this many kB of estimate
    18,  // 18: extra plan sources
    1,   // 19: extra palette orders
    0,   // 20: palette forms for grey images too
    16,  // 21: row-cost chain depth
    0,   // 22: exact-Up plans
    1,   // 23: run-friendly Huffman lengths
    40,  // 24: more basins only below this many kB of estimate
    0,   // 25: rounds for those light images
    150, // 26: lighter work from this many kB of estimate
    300, // 27: least work from this many kB of estimate
    32,  // 28: tier-2 ranking depth
    512, // 29: tier-2 tree depth
    30,  // 30: tier-2 block iterations
    24,  // 31: the set's time budget (predicted seconds at local speed)
];

/// How much work an image gets, by its estimate in bytes: 0 full, 1 lighter, 2 least.
fn tier_of(est: f64) -> usize {
    if est < param(26) as f64 * 1000.0 {
        0
    } else if est < param(27) as f64 * 1000.0 {
        1
    } else {
        2
    }
}

/// Images compressed so far in this run and their predicted seconds (the time guard's state).
static mut IMG_N: u32 = 0;
static mut PRED: f64 = 0.0;

/// The heaviest form's estimate of the image being compressed (bytes).
static mut HEAVY: f64 = 0.0;

pub(crate) fn param(k: usize) -> u32 {
    unsafe { (*std::ptr::addr_of!(PARAMS))[k] }
}

/// Work done so far in this run (millions of positions parsed or searched): deterministic, used to keep the whole
/// set inside its time budget.
#[no_mangle]
pub extern "C" fn work() -> u32 {
    unsafe { ((deflate::POS + deflate::FOUND + est::PLANW) / 1_000_000) as u32 }
}

/// The three work counters separately (millions): parse positions, search positions, planning units.
#[no_mangle]
pub extern "C" fn work_part(k: u32) -> u32 {
    unsafe { ([deflate::POS, deflate::FOUND, est::PLANW][k as usize] / 100_000) as u32 }
}

#[no_mangle]
pub extern "C" fn set_param(k: u32, v: u32) {
    unsafe { (*std::ptr::addr_of_mut!(PARAMS))[k as usize] = v }
}

#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[no_mangle]
pub extern "C" fn free(p: *mut u8, n: usize) {
    unsafe { drop(Vec::from_raw_parts(p, 0, n)) }
}

#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 {
    unsafe { (*std::ptr::addr_of!(RESULT)).as_ptr() }
}

fn luminance_order(cols: &[(u32, u32)]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..cols.len()).collect();
    let lum = |w: u32| 299 * (w & 0xff) + 587 * ((w >> 8) & 0xff) + 114 * ((w >> 16) & 0xff);
    idx.sort_by_key(|&i| (((cols[i].0 >> 24) != 255) as u32 ^ 1, lum(cols[i].0), cols[i].0));
    idx
}

/// Palette entries in the order their colours first appear in the image (rows top to bottom).
fn first_order(rgba: &[u8], cols: &[(u32, u32)]) -> Vec<usize> {
    let mut seen = vec![false; cols.len()];
    let mut idx = Vec::with_capacity(cols.len());
    let mut last = u32::MAX;
    for p in rgba.chunks_exact(4) {
        let w = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        if w == last {
            continue;
        }
        last = w;
        let i = cols.binary_search_by(|c| c.0.cmp(&w)).unwrap();
        if !seen[i] {
            seen[i] = true;
            idx.push(i);
            if idx.len() == cols.len() {
                break;
            }
        }
    }
    idx
}

static mut WIDTH: usize = 0;

fn wu_of(_rgba: &[u8], _cols: &[(u32, u32)]) -> usize {
    unsafe { WIDTH }
}

/// Palette entries chained so that colours that touch often (left/right and up/down neighbours) sit next to each
/// other: greedy nearest-neighbour from the commonest colour, extending at whichever end gains more.
fn adjacency_order(rgba: &[u8], cols: &[(u32, u32)], w: usize) -> Vec<usize> {
    let n = cols.len();
    let mut idx = vec![0u16; rgba.len() / 4];
    let mut last = u32::MAX;
    let mut li = 0u16;
    for (k, p) in rgba.chunks_exact(4).enumerate() {
        let wv = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        if wv != last {
            last = wv;
            li = cols.binary_search_by(|c| c.0.cmp(&wv)).unwrap() as u16;
        }
        idx[k] = li;
    }
    let mut adj = vec![0u64; n * n];
    for k in 0..idx.len() {
        let a = idx[k] as usize;
        if k % w != 0 {
            let b = idx[k - 1] as usize;
            if a != b {
                adj[a * n + b] += 1;
                adj[b * n + a] += 1;
            }
        }
        if k >= w {
            let b = idx[k - w] as usize;
            if a != b {
                adj[a * n + b] += 1;
                adj[b * n + a] += 1;
            }
        }
    }
    let start = (0..n).max_by_key(|&i| (cols[i].1, u32::MAX - cols[i].0)).unwrap();
    let mut used = vec![false; n];
    used[start] = true;
    let mut chain: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    chain.push_back(start);
    for _ in 1..n {
        let (head, tail) = (*chain.front().unwrap(), *chain.back().unwrap());
        let mut best = (0u64, 0u32, usize::MAX, false);
        for c in 0..n {
            if used[c] {
                continue;
            }
            let (wh, wt) = (adj[head * n + c], adj[tail * n + c]);
            let (wgt, front) = if wh > wt { (wh, true) } else { (wt, false) };
            let key = (wgt, cols[c].1);
            if best.2 == usize::MAX || key > (best.0, best.1) {
                best = (wgt, cols[c].1, c, front);
            }
        }
        used[best.2] = true;
        if best.3 {
            chain.push_front(best.2);
        } else {
            chain.push_back(best.2);
        }
    }
    chain.into_iter().collect()
}

fn count_order(cols: &[(u32, u32)]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..cols.len()).collect();
    idx.sort_by_key(|&i| (u32::MAX - cols[i].1, cols[i].0));
    idx
}

/// The 2D distances tried at every position besides the tree's: the left pixel, the row above and (by `set`) the
/// pixels up-left and up-right, two rows up and two pixels left.
fn alt_dists(bpp: usize, stride: usize, set: u32) -> [usize; 6] {
    let mut e = [bpp, stride, 0, 0, 0, 0];
    if set & 1 != 0 {
        e[2] = stride - bpp;
        e[3] = stride + bpp;
    }
    if set & 2 != 0 {
        e[4] = 2 * stride;
    }
    if set & 4 != 0 {
        e[5] = 2 * bpp;
    }
    e
}

/// The colour forms an image can be written in losslessly.
fn forms_of(rgba: &[u8]) -> Vec<png::Form> {
    let a = png::analyse(rgba);
    let mut forms: Vec<png::Form> = Vec::new();
    let grey_only = a.grey && param(20) == 0;
    if let (Some(cols), false) = (&a.colours, grey_only) {
        forms.push(png::palette_form(rgba, cols, &luminance_order(cols), "pal-lum"));
        forms.push(png::palette_form(rgba, cols, &count_order(cols), "pal-count"));
        if param(19) & 1 != 0 {
            forms.push(png::palette_form(rgba, cols, &first_order(rgba, cols), "pal-first"));
        }
        if param(19) & 2 != 0 {
            forms.push(png::palette_form(rgba, cols, &adjacency_order(rgba, cols, wu_of(rgba, cols)), "pal-adj"));
        }
    }
    if a.colours.is_none() || a.grey {
        forms.push(png::channel_form(rgba, &a));
    }
    forms
}

struct Plan {
    id: u32,
    form: usize,
    plan: Vec<u8>,
    bits: f64,
}

/// Rank filter plans for every form by the fast estimate: the five uniform plans, and strip plans chosen by Viterbi
/// over the rows' costs under each uniform filter, at several penalties for switching filters.
fn plans(forms: &[png::Form], wu: usize, hu: usize, effort: u32) -> Vec<Plan> {
    let mut est = est::Est::new();
    let mut out: Vec<Plan> = Vec::new();
    let strip = 16;
    let depth = param(21);
    for (fi, f) in forms.iter().enumerate() {
        let stride = wu * f.bpp + 1;
        let extra = [f.bpp, stride];
        let chunks = 8.0 * png::chunk_bytes(f) as f64;
        let mut per: Vec<Vec<f64>> = Vec::new();
        let mut raws: Vec<Vec<u8>> = Vec::new();
        let mut cheapest = f64::INFINITY;
        for t in 0..5u8 {
            let plan = vec![t; hu];
            let raw = filter::apply(&f.samples, wu, hu, f.bpp, &plan);
            est.parse(&raw, extra, depth);
            let mut rows = Vec::new();
            let b = est::price(&est.syms, stride, hu, strip, Some(&mut rows));
            cheapest = cheapest.min(b);
            per.push(rows);
            raws.push(raw);
        }
        // How heavy the image is (bytes of its cheapest uniform plan, roughly): heavy images get shallower searches.
        let heavy = cheapest / 8.0;
        unsafe {
            if heavy > *std::ptr::addr_of!(HEAVY) {
                HEAVY = heavy;
            }
        }
        let tier = tier_of(heavy);
        let rank_depth = [param(12), 32, param(28)][tier];
        let mut per_iter = per.into_iter();
        let mut per: Vec<Vec<f64>> = Vec::new();
        let mut per3: Vec<Vec<f64>> = Vec::new();
        for t in 0..5u8 {
            let plan = vec![t; hu];
            let raw = &raws[t as usize];
            let rows = per_iter.next().unwrap();
            est.parse(raw, extra, rank_depth);
            let mut rows3 = Vec::new();
            let bits = est::price(&est.syms, stride, hu, param(13) as usize, Some(&mut rows3)) + chunks;
            per3.push(rows3);
            dbg(2, (fi * 100 + t as usize) as u32, (bits / 8.0) as u32);
            per.push(rows);
            out.push(Plan { id: (fi * 100 + t as usize) as u32, form: fi, plan, bits });
        }
        let mut extra_plans: Vec<Vec<u8>> = vec![filter::minsum(&f.samples, wu, hu, f.bpp), filter::brute(&f.samples, wu, hu, f.bpp, 16, 0.0)];
        if param(9) & 1 != 0 {
            let sws: &[f64] = if tier == 0 { &[50.0, 200.0, 800.0] } else { &[200.0] };
            for &sw in sws {
                extra_plans.push(filter::brute(&f.samples, wu, hu, f.bpp, 16, sw));
            }
        }
        for lam in [150.0f64, 500.0, 1500.0, 5000.0] {
            extra_plans.push(filter::viterbi(&per, hu, lam));
        }
        if param(18) & 1 != 0 {
            for lam in [50.0f64, 15000.0] {
                extra_plans.push(filter::viterbi(&per, hu, lam));
            }
        }
        if param(18) & 2 != 0 && tier == 0 {
            // row costs from a deeper parse priced by 64-row codes
            let mut per2: Vec<Vec<f64>> = Vec::new();
            for t in 0..5usize {
                est.parse(&raws[t], extra, 32);
                let mut rows = Vec::new();
                est::price(&est.syms, stride, hu, 64, Some(&mut rows));
                per2.push(rows);
            }
            for lam in [150.0f64, 500.0, 1500.0, 5000.0] {
                extra_plans.push(filter::viterbi(&per2, hu, lam));
            }
            if param(18) & 32 != 0 {
                for lam in [300.0f64, 1000.0, 3000.0] {
                    extra_plans.push(filter::viterbi(&per2, hu, lam));
                }
            }
        }
        if param(22) & 2 != 0 {
            for sw in [0.0, 50.0, 200.0, 800.0] {
                extra_plans.push(filter::brute_x(&f.samples, wu, hu, f.bpp, 16, sw, true));
            }
        }
        if param(22) & 1 != 0 {
            // exact-Up: rows equal to the row above take Up (a row of zeros), the others keep a base plan's filter
            let rowb = wu * f.bpp;
            let same: Vec<bool> = (0..hu).map(|y| y > 0 && f.samples[y * rowb..(y + 1) * rowb] == f.samples[(y - 1) * rowb..y * rowb]).collect();
            let bases: Vec<Vec<u8>> = vec![vec![0u8; hu], filter::viterbi(&per, hu, 500.0), filter::viterbi(&per, hu, 1500.0)];
            for base in bases {
                let plan: Vec<u8> = (0..hu).map(|y| if same[y] { 2 } else { base[y] }).collect();
                extra_plans.push(plan);
            }
        }
        if param(18) & 16 != 0 && tier == 0 {
            for lam in [300.0f64, 1000.0, 3000.0] {
                extra_plans.push(filter::viterbi(&per, hu, lam));
            }
        }
        if param(18) & 8 != 0 {
            for lam in [150.0f64, 500.0, 1500.0, 5000.0] {
                extra_plans.push(filter::viterbi(&per3, hu, lam));
            }
        }
        if param(18) & 4 != 0 {
            for sw in [0.0, 100.0, 400.0] {
                extra_plans.push(filter::brute(&f.samples, wu, hu, f.bpp, 64, sw));
            }
        }
        for (k, plan) in extra_plans.into_iter().enumerate() {
            if out.iter().any(|p| p.form == fi && p.plan == plan) {
                continue;
            }
            let raw = filter::apply(&f.samples, wu, hu, f.bpp, &plan);
            est.parse(&raw, extra, rank_depth);
            let bits = est::price(&est.syms, stride, hu, param(13) as usize, None) + chunks;
            dbg(2, (fi * 100 + 10 + k) as u32, (bits / 8.0) as u32);
            out.push(Plan { id: (fi * 100 + 10 + k) as u32, form: fi, plan, bits });
        }
    }
    if effort == 200 {
        // estimator variants for every plan (analysis only)
        for p in out.iter() {
            let f = &forms[p.form];
            let stride = wu * f.bpp + 1;
            let raw = filter::apply(&f.samples, wu, hu, f.bpp, &p.plan);
            let chunks = 8.0 * png::chunk_bytes(f) as f64;
            let mut k = 0u32;
            for dep in [8u32, 32, 128] {
                est.parse(&raw, [f.bpp, stride], dep);
                for strip in [16usize, 64, 720] {
                    let b = est::price(&est.syms, stride, hu, strip, None) + chunks;
                    dbg(50 + k, p.id, (b / 8.0) as u32);
                    k += 1;
                }
            }
        }
    }
    out.sort_by(|a, b| a.bits.partial_cmp(&b.bits).unwrap());
    if effort >= 3 && effort < 100 {
        // Refine the best plan strip by strip; keep it when the whole-stream estimate agrees.
        let top = &out[0];
        let f = &forms[top.form];
        let stride = wu * f.bpp + 1;
        let mut plan = top.plan.clone();
        let rows = (effort as usize / 10).max(1);
        filter::refine(&f.samples, wu, hu, f.bpp, &mut plan, rows, 2, 8, 16384, &mut est);
        let raw = filter::apply(&f.samples, wu, hu, f.bpp, &plan);
        est.parse(&raw, [f.bpp, stride], 8 + 8 * effort.min(4));
        let bits = est::price(&est.syms, stride, hu, 16, None) + 8.0 * png::chunk_bytes(f) as f64;
        dbg(4, (bits / 8.0) as u32, (top.bits / 8.0) as u32);
        let id = 900 + top.form as u32;
        let form = top.form;
        out.insert(0, Plan { id, form, plan, bits });
    }
    out
}

#[no_mangle]
pub extern "C" fn compress(ptr: *const u8, w: u32, h: u32, effort: u32) -> u32 {
    let rgba = unsafe { std::slice::from_raw_parts(ptr, (w * h * 4) as usize) };
    let (wu, hu) = (w as usize, h as usize);
    unsafe { WIDTH = wu };
    let forms = forms_of(rgba);
    unsafe { HEAVY = 0.0 };
    let ranked = plans(&forms, wu, hu, effort);
    let tier = tier_of(unsafe { HEAVY });
    let heavy = tier > 0;
    // Set-wide time guard: a predicted cost per image (seconds, by its theme and estimate, fitted on local sets),
    // summed over the images done; when this image's full work and a reserve for the ones left would pass the
    // budget, it gets the fast final. Deterministic: it reads no clock.
    let est_k = unsafe { HEAVY } / 1000.0;
    let a = png::analyse(rgba);
    let (c0, c1) = if a.colours.is_some() && !a.grey {
        (0.89, 0.0701)
    } else if a.grey {
        (1.52, 0.0053)
    } else if !a.opaque {
        (2.62, 0.0040)
    } else {
        (2.29, 0.0043)
    };
    let pred = c0 + c1 * est_k;
    let (done, spent) = unsafe { (IMG_N, PRED) };
    let left = 7u32.saturating_sub(done) as f64;
    let fast = spent + pred + left * 1.6 > param(31) as f64;
    dbg(7, (pred * 1000.0) as u32, fast as u32);
    unsafe {
        IMG_N += 1;
        PRED += if fast { pred * 0.6 } else { pred };
    }
    dbg(6, unsafe { HEAVY } as u32, heavy as u32);
    // The optimal parse of the best one or two plans.
    let mut best: Option<Vec<u8>> = None;
    let finals = if effort >= 100 {
        ranked.len()
    } else if ranked.len() > 1 && ranked[1].bits < ranked[0].bits * (1.0 + param(6) as f64 / 1000.0) && unsafe { HEAVY } < param(17) as f64 * 1000.0 {
        2
    } else {
        1
    };
    unsafe {
        deflate::PATIENCE = param(4);
        deflate::KICKS = param(8);
        deflate::BASINS = if !fast && unsafe { HEAVY } < param(24) as f64 * 1000.0 { param(10).max(1) } else { 1 };
        deflate::SPLIT_DP = param(11);
        deflate::NO_FIXED = param(14);
        deflate::EXACT_TAIL = param(16);
        deflate::RLE_HUFF = param(23);
    }
    if effort == 150 {
        // experiment: recombine the top two plans of one form by their rows' exact costs
        let a = &ranked[0];
        if let Some(b) = ranked.iter().skip(1).find(|p| p.form == a.form) {
            let f = &forms[a.form];
            let stride = wu * f.bpp + 1;
            let fin = Params {
                mf: MfParams { depth: if f.bpp == 1 { param(0) } else { param(1) }, extra: alt_dists(f.bpp, stride, 0), deep: param(2) as usize, deep_insert: true, alt_codes: false },
                global_iters: 1,
                block_iters: param(3),
                row: stride,
                rounds: if heavy { 1 } else { param(5) },
            };
            let ra = filter::apply(&f.samples, wu, hu, f.bpp, &a.plan);
            let ba = deflate::deflate_blocks(&ra, &fin);
            let rows_a = deflate::row_bits(&ba, stride, hu);
            let rb = filter::apply(&f.samples, wu, hu, f.bpp, &b.plan);
            let bb = deflate::deflate_blocks(&rb, &fin);
            let rows_b = deflate::row_bits(&bb, stride, hu);
            dbg(70, deflate::write(&ba).len() as u32, deflate::write(&bb).len() as u32);
            for (k, lam) in [0.0f64, 300.0, 1500.0, 6000.0].iter().enumerate() {
                let choice = filter::viterbi(&[rows_a.clone(), rows_b.clone()], hu, *lam);
                let plan: Vec<u8> = (0..hu).map(|y| if choice[y] == 0 { a.plan[y] } else { b.plan[y] }).collect();
                let rc = filter::apply(&f.samples, wu, hu, f.bpp, &plan);
                let dc = deflate::deflate(&rc, &fin);
                let sw = (1..hu).filter(|&y| choice[y] != choice[y - 1]).count();
                dbg(71 + k as u32, sw as u32, dc.len() as u32);
            }
        }
    }
    for c in ranked.iter().take(finals) {
        let f = &forms[c.form];
        let raw = filter::apply(&f.samples, wu, hu, f.bpp, &c.plan);
        let stride = wu * f.bpp + 1;
        let fin = Params {
            mf: MfParams { depth: if fast { 128 } else if tier == 2 { param(29) } else if f.bpp == 1 { param(0) } else { param(1) }, extra: alt_dists(f.bpp, stride, param(7)), deep: param(2) as usize, deep_insert: true, alt_codes: param(7) & 8 != 0 },
            global_iters: param(15),
            block_iters: if fast { 12 } else { [param(3), param(3), param(30)][tier] },
            row: stride,
            rounds: if heavy { 1 } else if unsafe { HEAVY } < param(24) as f64 * 1000.0 { param(25).max(param(5)) } else { param(5) },
        };
        let blocks = deflate::deflate_blocks(&raw, &fin);
        if effort == 7 {
            let rb = deflate::row_bits(&blocks, stride, hu);
            for band in 0..hu / 40 {
                let v: f64 = rb[band * 40..band * 40 + 40].iter().sum();
                let fl: Vec<u8> = c.plan[band * 40..band * 40 + 40].to_vec();
                let mut hist = [0u32; 5];
                for x in fl {
                    hist[x as usize] += 1;
                }
                dbg(80 + band as u32, (v / 8.0) as u32, hist[0] * 10000 + hist[2] * 100 + hist[4]);
            }
        }
        let d = deflate::write(&blocks);
        let z = png::zlib_wrap(&d, &raw);
        let out = png::png(w, h, f, &z);
        dbg(3, c.id, out.len() as u32);
        if best.as_ref().map_or(true, |b| out.len() < b.len()) {
            best = Some(out);
        }
    }
    let out = best.unwrap();
    let len = out.len() as u32;
    unsafe {
        *std::ptr::addr_of_mut!(RESULT) = out;
    }
    len
}

/// Test hook: raw deflate of a buffer with explicit settings (for local checks only).
#[no_mangle]
pub extern "C" fn deflate_raw(ptr: *const u8, n: u32, depth: u32, giters: u32, biters: u32, rounds: u32, stride: u32, bpp: u32, deep: u32) -> u32 {
    unsafe { deflate::PATIENCE = giters / 10 % 10; deflate::KICKS = giters / 100 % 10; deflate::BASINS = 1 + giters / 1000 % 10; deflate::SPLIT_DP = giters / 10000 % 10000; deflate::ZERO_PEN10 = 10 + bpp / 100 % 100; deflate::EXACT_TAIL = giters / 100000000; deflate::SPLIT_GRAN = 1 + bpp / 10000 % 10; deflate::RLE_HUFF = bpp / 100000; }
    let giters = giters % 10;
    let d = unsafe { std::slice::from_raw_parts(ptr, n as usize) };
    let bpp = bpp % 100;
    let p = Params {
        mf: MfParams { depth, extra: alt_dists(bpp as usize, (stride & 0x7fffffff) as usize, 0), deep: deep as usize, deep_insert: true, alt_codes: stride & 0x80000000 != 0 },
        global_iters: giters,
        block_iters: biters,
        row: (stride & 0x7fffffff) as usize,
        rounds,
    };
    let out = deflate::deflate(d, &p);
    let len = out.len() as u32;
    unsafe {
        *std::ptr::addr_of_mut!(RESULT) = out;
    }
    len
}
