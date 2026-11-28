// png-squeeze entry: reads each screenshot (/input/<id>/image.png), re-encodes it losslessly as the smallest PNG the
// WebAssembly encoder (squeeze.wasm, built from wasm/src) finds, and writes /output/<id>/image.png.
// Deterministic: no clock, no randomness, a fixed amount of work per image.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateSync, inflateSync } from 'node:zlib';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const HERE = dirname(fileURLToPath(import.meta.url));

/** Decode a PNG of bit depth 8 (any of the five colour types) to RGBA. */
export function decode(buf: Uint8Array): { rgba: Uint8Array; width: number; height: number } {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let ct = 6;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  while (at < buf.length) {
    const len = dv.getUint32(at);
    const type = String.fromCharCode(buf[at + 4], buf[at + 5], buf[at + 6], buf[at + 7]);
    const data = buf.subarray(at + 8, at + 8 + len);
    if (type === 'IHDR') {
      width = dv.getUint32(at + 8);
      height = dv.getUint32(at + 12);
      ct = data[9];
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported PNG');
    } else if (type === 'PLTE') plte = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    at += 12 + len;
  }
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[ct as 0 | 2 | 3 | 4 | 6];
  const raw = new Uint8Array(inflateSync(Buffer.concat(idat)));
  const stride = width * ch;
  const px = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? px[o + x - ch] : 0;
      const b = y > 0 ? px[o + x - stride] : 0;
      const c = x >= ch && y > 0 ? px[o + x - stride - ch] : 0;
      let p = 0;
      if (f === 1) p = a;
      else if (f === 2) p = b;
      else if (f === 3) p = (a + b) >> 1;
      else if (f === 4) {
        const q = a + b - c;
        const pa = Math.abs(q - a);
        const pb = Math.abs(q - b);
        const pc = Math.abs(q - c);
        p = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      px[o + x] = (raw[src + x] + p) & 255;
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    let r = 0, g = 0, b = 0, a = 255;
    if (ct === 6) { r = px[i * 4]; g = px[i * 4 + 1]; b = px[i * 4 + 2]; a = px[i * 4 + 3]; }
    else if (ct === 2) {
      r = px[i * 3]; g = px[i * 3 + 1]; b = px[i * 3 + 2];
      if (trns && trns.length >= 6 && r === trns[1] && g === trns[3] && b === trns[5]) a = 0;
    } else if (ct === 0) {
      r = g = b = px[i];
      if (trns && trns.length >= 2 && r === trns[1]) a = 0;
    } else if (ct === 4) { r = g = b = px[i * 2]; a = px[i * 2 + 1]; }
    else if (ct === 3 && plte) {
      const k = px[i];
      r = plte[k * 3]; g = plte[k * 3 + 1]; b = plte[k * 3 + 2];
      a = trns && k < trns.length ? trns[k] : 255;
    }
    rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = a;
  }
  return { rgba, width, height };
}

type Exports = {
  memory: WebAssembly.Memory;
  alloc: (n: number) => number;
  free: (p: number, n: number) => void;
  compress: (p: number, w: number, h: number, effort: number) => number;
  result_ptr: () => number;
};

/** The encoder, instantiated once; `note` receives its progress notes. */
export function load(note: (tag: number, a: number, b: number) => void = () => {}): Exports {
  const bytes = readFileSync(join(HERE, 'squeeze.wasm'));
  const mod = new WebAssembly.Module(bytes);
  return new WebAssembly.Instance(mod, { env: { note } }).exports as unknown as Exports;
}

/** Re-encode one RGBA image; returns the PNG bytes. */
export function squeeze(ex: Exports, rgba: Uint8Array, width: number, height: number, effort = 1): Uint8Array {
  const p = ex.alloc(rgba.length);
  new Uint8Array(ex.memory.buffer, p, rgba.length).set(rgba);
  const len = ex.compress(p, width, height, effort);
  const out = new Uint8Array(ex.memory.buffer, ex.result_ptr(), len).slice();
  ex.free(p, rgba.length);
  return out;
}

const CRC = new Int32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c;
});

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  let c = -1;
  for (let i = 4; i < 8 + data.length; i++) c = CRC[(c ^ out[i]) & 255] ^ (c >>> 8);
  dv.setUint32(8 + data.length, (c ^ -1) >>> 0);
  return out;
}

/** A plain, always-valid encoding (RGBA, Paeth rows, zlib 9): the safety net if the encoder's output fails to verify. */
export function plain(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const stride = width * 4;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 4;
    for (let x = 0; x < stride; x++) {
      const i = y * stride + x;
      const a = x >= 4 ? rgba[i - 4] : 0;
      const b = y > 0 ? rgba[i - stride] : 0;
      const c = x >= 4 && y > 0 ? rgba[i - stride - 4] : 0;
      const q = a + b - c;
      const pa = Math.abs(q - a);
      const pb = Math.abs(q - b);
      const pc = Math.abs(q - c);
      const p = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      raw[y * (stride + 1) + 1 + x] = (rgba[i] - p) & 255;
    }
  }
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const parts = [Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', ihdr), chunk('IDAT', new Uint8Array(deflateSync(raw, { level: 9 }))), chunk('IEND', new Uint8Array(0))];
  return Buffer.concat(parts);
}

/** Whether png decodes to exactly rgba. */
export function verify(png: Uint8Array, rgba: Uint8Array, width: number, height: number): boolean {
  try {
    const back = decode(png);
    if (back.width !== width || back.height !== height || back.rgba.length !== rgba.length) return false;
    for (let i = 0; i < rgba.length; i++) if (back.rgba[i] !== rgba[i]) return false;
    return true;
  } catch {
    return false;
  }
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('main.ts')) {
  const ex = load();
  for (const id of readdirSync(I).sort()) {
    const img = decode(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
    let png: Uint8Array;
    try {
      png = squeeze(ex, img.rgba, img.width, img.height);
      if (!verify(png, img.rgba, img.width, img.height)) png = plain(img.rgba, img.width, img.height);
    } catch {
      png = plain(img.rgba, img.width, img.height);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'image.png'), png);
  }
}
