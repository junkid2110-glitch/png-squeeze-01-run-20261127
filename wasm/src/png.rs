// What an image holds, the lossless forms (colour types) it can be written in, and the PNG container.

pub struct Form {
    pub colour_type: u8,
    pub bpp: usize,
    pub samples: Vec<u8>,
    pub plte: Option<Vec<u8>>,
    pub trns: Option<Vec<u8>>,
    pub name: &'static str,
}

pub struct Analysis {
    pub opaque: bool,
    pub grey: bool,
    /// Distinct colours (as RGBA words, little-endian packed) with counts, when at most 256.
    pub colours: Option<Vec<(u32, u32)>>,
}

#[inline(always)]
fn word(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

pub fn analyse(rgba: &[u8]) -> Analysis {
    let n = rgba.len() / 4;
    let mut opaque = true;
    let mut grey = true;
    // small open-addressing table
    const TS: usize = 1024;
    let mut keys = vec![0u32; TS];
    let mut used = vec![false; TS];
    let mut cnt = vec![0u32; TS];
    let mut ncol = 0usize;
    let mut many = false;
    for i in 0..n {
        let p = &rgba[i * 4..i * 4 + 4];
        if p[3] != 255 {
            opaque = false;
        }
        if p[0] != p[1] || p[0] != p[2] {
            grey = false;
        }
        if !many {
            let w = word(p);
            let mut h = (w.wrapping_mul(0x9E3779B1) >> 22) as usize;
            loop {
                if !used[h] {
                    if ncol == 256 {
                        many = true;
                        break;
                    }
                    used[h] = true;
                    keys[h] = w;
                    cnt[h] = 1;
                    ncol += 1;
                    break;
                }
                if keys[h] == w {
                    cnt[h] += 1;
                    break;
                }
                h = (h + 1) & (TS - 1);
            }
        }
    }
    let colours = if many {
        None
    } else {
        let mut v: Vec<(u32, u32)> = (0..TS).filter(|&h| used[h]).map(|h| (keys[h], cnt[h])).collect();
        v.sort_unstable();
        Some(v)
    };
    Analysis { opaque, grey, colours }
}

/// The one fully transparent value a tRNS key can stand for (every non-opaque pixel exactly it at alpha 0, no opaque
/// pixel of that value), as an RGB word (grey: r).
pub fn transparent_key(rgba: &[u8], grey: bool) -> Option<u32> {
    let mut key: Option<u32> = None;
    for p in rgba.chunks_exact(4) {
        if p[3] == 255 {
            continue;
        }
        if p[3] != 0 {
            return None;
        }
        let v = if grey { p[0] as u32 } else { ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32 };
        match key {
            None => key = Some(v),
            Some(k) if k != v => return None,
            _ => {}
        }
    }
    let k = key?;
    for p in rgba.chunks_exact(4) {
        if p[3] != 255 {
            continue;
        }
        let v = if grey { p[0] as u32 } else { ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32 };
        if v == k {
            return None;
        }
    }
    Some(k)
}

fn samples_of(rgba: &[u8], ct: u8) -> Vec<u8> {
    match ct {
        6 => rgba.to_vec(),
        0 => rgba.chunks_exact(4).map(|p| p[0]).collect(),
        4 => {
            let mut v = Vec::with_capacity(rgba.len() / 2);
            for p in rgba.chunks_exact(4) {
                v.push(p[0]);
                v.push(p[3]);
            }
            v
        }
        _ => {
            let mut v = Vec::with_capacity(rgba.len() / 4 * 3);
            for p in rgba.chunks_exact(4) {
                v.extend_from_slice(&p[..3]);
            }
            v
        }
    }
}

/// A palette form with entries in `order` (the transparent ones are moved first, so tRNS stays short).
pub fn palette_form(rgba: &[u8], cols: &[(u32, u32)], order: &[usize], name: &'static str) -> Form {
    // transparent entries first, keeping `order` among each group
    let mut ord: Vec<usize> = order.iter().copied().filter(|&i| (cols[i].0 >> 24) != 255).collect();
    let ntr = ord.len();
    ord.extend(order.iter().copied().filter(|&i| (cols[i].0 >> 24) == 255));
    let mut plte = Vec::with_capacity(ord.len() * 3);
    let mut trns = Vec::new();
    for (k, &i) in ord.iter().enumerate() {
        let w = cols[i].0;
        plte.push(w as u8);
        plte.push((w >> 8) as u8);
        plte.push((w >> 16) as u8);
        if k < ntr {
            trns.push((w >> 24) as u8);
        }
    }
    // index lookup: sorted cols by word -> palette slot
    let mut slot = vec![0u8; cols.len()];
    for (k, &i) in ord.iter().enumerate() {
        slot[i] = k as u8;
    }
    let mut samples = Vec::with_capacity(rgba.len() / 4);
    let mut last_w = u32::MAX;
    let mut last_s = 0u8;
    for p in rgba.chunks_exact(4) {
        let w = word(p);
        if w != last_w {
            let i = cols.binary_search_by(|c| c.0.cmp(&w)).unwrap();
            last_w = w;
            last_s = slot[i];
        }
        samples.push(last_s);
    }
    Form { colour_type: 3, bpp: 1, samples, plte: Some(plte), trns: if ntr > 0 { Some(trns) } else { None }, name }
}

/// The non-palette form (grey, grey+alpha, RGB, RGBA; a tRNS key where it holds).
pub fn channel_form(rgba: &[u8], a: &Analysis) -> Form {
    let key = if a.opaque { None } else { transparent_key(rgba, a.grey) };
    let (ct, trns) = if a.grey {
        if a.opaque || key.is_some() {
            (0u8, key.map(|k| vec![0, k as u8]))
        } else {
            (4u8, None)
        }
    } else if a.opaque || key.is_some() {
        (2u8, key.map(|k| vec![0, (k >> 16) as u8, 0, (k >> 8) as u8, 0, k as u8]))
    } else {
        (6u8, None)
    };
    let bpp = match ct {
        0 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    Form { colour_type: ct, bpp, samples: samples_of(rgba, ct), plte: None, trns, name: "channels" }
}

static mut CRC_TABLE: [u32; 256] = [0; 256];

fn crc_table() -> &'static [u32; 256] {
    unsafe {
        let t = &mut *std::ptr::addr_of_mut!(CRC_TABLE);
        if t[1] == 0 {
            for n in 0..256u32 {
                let mut c = n;
                for _ in 0..8 {
                    c = if c & 1 != 0 { 0xedb88320 ^ (c >> 1) } else { c >> 1 };
                }
                t[n as usize] = c;
            }
        }
        &*std::ptr::addr_of!(CRC_TABLE)
    }
}

fn crc32(b: &[u8]) -> u32 {
    let t = crc_table();
    let mut c = 0xffffffffu32;
    for &x in b {
        c = t[((c ^ x as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c ^ 0xffffffff
}

pub fn adler32(b: &[u8]) -> u32 {
    let (mut a, mut s) = (1u32, 0u32);
    for chunk in b.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            s += a;
        }
        a %= 65521;
        s %= 65521;
    }
    (s << 16) | a
}

fn chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let at = out.len();
    out.extend_from_slice(ty);
    out.extend_from_slice(data);
    let c = crc32(&out[at..]);
    out.extend_from_slice(&c.to_be_bytes());
}

/// Bytes the form's PLTE and tRNS chunks take.
pub fn chunk_bytes(f: &Form) -> usize {
    f.plte.as_ref().map_or(0, |p| 12 + p.len()) + f.trns.as_ref().map_or(0, |t| 12 + t.len())
}

pub fn png(w: u32, h: u32, f: &Form, zlib: &[u8]) -> Vec<u8> {
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, f.colour_type, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    if let Some(p) = &f.plte {
        chunk(&mut out, b"PLTE", p);
    }
    if let Some(t) = &f.trns {
        chunk(&mut out, b"tRNS", t);
    }
    chunk(&mut out, b"IDAT", zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

pub fn zlib_wrap(deflate: &[u8], raw: &[u8]) -> Vec<u8> {
    let mut z = Vec::with_capacity(deflate.len() + 6);
    z.push(0x78);
    z.push(0xda);
    z.extend_from_slice(deflate);
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}
