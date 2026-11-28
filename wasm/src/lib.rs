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
static mut PARAMS: [u32; 16] = [
    512, // 0: tree depth, 1 byte per pixel
    512, // 1: tree depth, more bytes per pixel
    280, // 2: deep-run threshold
    30,  // 3: block iterations
    5,   // 4: patience
    2,   // 5: rounds
    0,   // 6: second final when the runner-up is within this many per mille (0 = never)
    0,   // 7: extra 2D distance set
    0,   // 8: kicks
    1,   // 9: hysteresis brute plans
    1,   // 10: basins
    0,   // 11: split mode
    128, // 12: ranking estimate chain depth
    720, // 13: ranking estimate strip rows (720 = one code for the image)
    0,   // 14: no fixed blocks (debug)
    250, // 15: heavy image threshold, kB of estimate
];

/// The heaviest form's estimate of the image being compressed (bytes).
static mut HEAVY: f64 = 0.0;

pub(crate) fn param(k: usize) -> u32 {
    unsafe { (*std::ptr::addr_of!(PARAMS))[k] }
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
    if let Some(cols) = &a.colours {
        forms.push(png::palette_form(rgba, cols, &luminance_order(cols), "pal-lum"));
        forms.push(png::palette_form(rgba, cols, &count_order(cols), "pal-count"));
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
    let depth = 8 + 8 * effort.min(4);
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
        let rank_depth = if heavy < param(15) as f64 * 1000.0 { param(12) } else if heavy < 2.0 * param(15) as f64 * 1000.0 { param(12) / 3 } else { param(12) / 8 };
        let mut per_iter = per.into_iter();
        let mut per: Vec<Vec<f64>> = Vec::new();
        for t in 0..5u8 {
            let plan = vec![t; hu];
            let raw = &raws[t as usize];
            let rows = per_iter.next().unwrap();
            est.parse(raw, extra, rank_depth);
            let bits = est::price(&est.syms, stride, hu, param(13) as usize, None) + chunks;
            dbg(2, (fi * 100 + t as usize) as u32, (bits / 8.0) as u32);
            per.push(rows);
            out.push(Plan { id: (fi * 100 + t as usize) as u32, form: fi, plan, bits });
        }
        let mut extra_plans: Vec<Vec<u8>> = vec![filter::minsum(&f.samples, wu, hu, f.bpp), filter::brute(&f.samples, wu, hu, f.bpp, 16, 0.0)];
        if param(9) & 1 != 0 {
            for sw in [50.0, 200.0, 800.0] {
                extra_plans.push(filter::brute(&f.samples, wu, hu, f.bpp, 16, sw));
            }
        }
        for lam in [150.0f64, 500.0, 1500.0, 5000.0] {
            extra_plans.push(filter::viterbi(&per, hu, lam));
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
    let forms = forms_of(rgba);
    unsafe { HEAVY = 0.0 };
    let ranked = plans(&forms, wu, hu, effort);
    let heavy = unsafe { HEAVY } > param(15) as f64 * 1000.0;
    dbg(6, unsafe { HEAVY } as u32, heavy as u32);
    // The optimal parse of the best one or two plans.
    let mut best: Option<Vec<u8>> = None;
    let finals = if effort >= 100 {
        ranked.len()
    } else if ranked.len() > 1 && ranked[1].bits < ranked[0].bits * (1.0 + param(6) as f64 / 1000.0) {
        2
    } else {
        1
    };
    unsafe {
        deflate::PATIENCE = param(4);
        deflate::KICKS = param(8);
        deflate::BASINS = param(10).max(1);
        deflate::SPLIT_DP = param(11);
        deflate::NO_FIXED = param(14);
    }
    for c in ranked.iter().take(finals) {
        let f = &forms[c.form];
        let raw = filter::apply(&f.samples, wu, hu, f.bpp, &c.plan);
        let stride = wu * f.bpp + 1;
        let fin = Params {
            mf: MfParams { depth: if f.bpp == 1 { param(0) } else { param(1) }, extra: alt_dists(f.bpp, stride, param(7)), deep: param(2) as usize, deep_insert: true, alt_codes: param(7) & 8 != 0 },
            global_iters: 1,
            block_iters: param(3),
            row: stride,
            rounds: if heavy { 1 } else { param(5) },
        };
        let d = deflate::deflate(&raw, &fin);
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
    unsafe { deflate::PATIENCE = giters / 10 % 10; deflate::KICKS = giters / 100 % 10; deflate::BASINS = 1 + giters / 1000 % 10; deflate::SPLIT_DP = giters / 10000; }
    let giters = giters % 10;
    let d = unsafe { std::slice::from_raw_parts(ptr, n as usize) };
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
