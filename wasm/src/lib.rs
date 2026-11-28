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
    0, 0, 0, 0, 0, 0, 0, 0, 0,
];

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
        for t in 0..5u8 {
            let plan = vec![t; hu];
            let raw = filter::apply(&f.samples, wu, hu, f.bpp, &plan);
            est.parse(&raw, extra, depth);
            let mut rows = Vec::new();
            let bits = est::price(&est.syms, stride, hu, strip, Some(&mut rows)) + chunks;
            dbg(2, (fi * 100 + t as usize) as u32, (bits / 8.0) as u32);
            per.push(rows);
            out.push(Plan { id: (fi * 100 + t as usize) as u32, form: fi, plan, bits });
        }
        let mut extra_plans: Vec<Vec<u8>> = vec![filter::minsum(&f.samples, wu, hu, f.bpp), filter::brute(&f.samples, wu, hu, f.bpp, 16)];
        for lam in [150.0f64, 500.0, 1500.0, 5000.0] {
            extra_plans.push(filter::viterbi(&per, hu, lam));
        }
        for (k, plan) in extra_plans.into_iter().enumerate() {
            if out.iter().any(|p| p.form == fi && p.plan == plan) {
                continue;
            }
            let raw = filter::apply(&f.samples, wu, hu, f.bpp, &plan);
            est.parse(&raw, extra, depth);
            let bits = est::price(&est.syms, stride, hu, strip, None) + chunks;
            dbg(2, (fi * 100 + 10 + k) as u32, (bits / 8.0) as u32);
            out.push(Plan { id: (fi * 100 + 10 + k) as u32, form: fi, plan, bits });
        }
    }
    out.sort_by(|a, b| a.bits.partial_cmp(&b.bits).unwrap());
    if effort >= 3 {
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
    let ranked = plans(&forms, wu, hu, effort);
    // The optimal parse of the best one or two plans.
    let mut best: Option<Vec<u8>> = None;
    let finals = if effort >= 100 {
        ranked.len()
    } else if ranked.len() > 1 && ranked[1].bits < ranked[0].bits * (1.0 + param(6) as f64 / 1000.0) {
        2
    } else {
        1
    };
    unsafe { deflate::PATIENCE = param(4) };
    for c in ranked.iter().take(finals) {
        let f = &forms[c.form];
        let raw = filter::apply(&f.samples, wu, hu, f.bpp, &c.plan);
        let stride = wu * f.bpp + 1;
        let fin = Params {
            mf: MfParams { depth: if f.bpp == 1 { param(0) } else { param(1) }, extra: [f.bpp, stride, 0], deep: param(2) as usize, deep_insert: true },
            global_iters: 1,
            block_iters: param(3),
            row: stride,
            rounds: param(5),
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
    unsafe { deflate::PATIENCE = giters / 10; }
    let giters = giters % 10;
    let d = unsafe { std::slice::from_raw_parts(ptr, n as usize) };
    let p = Params {
        mf: MfParams { depth, extra: [bpp as usize, stride as usize, 0], deep: deep as usize, deep_insert: true },
        global_iters: giters,
        block_iters: biters,
        row: stride as usize,
        rounds,
    };
    let out = deflate::deflate(d, &p);
    let len = out.len() as u32;
    unsafe {
        *std::ptr::addr_of_mut!(RESULT) = out;
    }
    len
}
