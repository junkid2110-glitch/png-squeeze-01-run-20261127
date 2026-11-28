// Local bench: runs the encoder on the kit's practice set, checks each PNG with the kit's own decoder, and prints
// bytes, points (from the practice keys) and time per image. Not part of the entry's run.
//   node tools/bench.mjs <kit dir> [ids...] [--effort N] [--quiet]
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { decode, load, squeeze } from '../main.ts';

const args = process.argv.slice(2);
const kit = resolve(args[0]);
let effort = 1;
let quiet = false;
const ids = [];
const params = [];
let setDir = null;
for (let i = 1; i < args.length; i++) {
  if (args[i] === '--effort') effort = Number(args[++i]);
  else if (args[i] === '--quiet') quiet = true;
  else if (args[i] === '--set') setDir = resolve(args[++i]);
  else if (args[i] === '--param') params.push(args[++i].split('=').map(Number));
  else ids.push(args[i]);
}
const { decodePng } = await import(join(kit, 'program/scorer/checker/png.mjs'));
const base = setDir ?? join(kit, 'practice');
const manifest = JSON.parse(readFileSync(join(base, 'reference/manifest.json'), 'utf8'));
let t0 = performance.now();
let last = t0;
const ex = load((tag, a, b) => {
  const now = performance.now();
  if (!quiet) console.log(`    [${(now - last).toFixed(0).padStart(6)} ms] note ${tag} ${a} ${b}`);
  last = now;
});
for (const [k, v] of params) ex.set_param(k, v);
let total = 0;
let n = 0;
const all = performance.now();
for (const inst of manifest.instances) {
  if (ids.length && !ids.includes(inst.id)) continue;
  const img = decode(new Uint8Array(readFileSync(join(base, 'input', inst.id, 'image.png'))));
  t0 = performance.now();
  last = t0;
  const png = squeeze(ex, img.rgba, img.width, img.height, effort);
  const ms = performance.now() - t0;
  const back = decodePng(png);
  let ok = back.ok && back.width === img.width && back.height === img.height;
  if (ok) for (let i = 0; i < img.rgba.length; i++) if (back.rgba[i] !== img.rgba[i]) { ok = false; break; }
  const k = inst.key;
  const pts = ok ? Math.max(0, Math.min(1000, (1000 * (k.floor_bytes - png.length)) / (k.floor_bytes - k.target_bytes))) : 0;
  total += pts;
  n++;
  if (!quiet) console.log(`parts ${ex.work_part(0)} ${ex.work_part(1)} ${ex.work_part(2)} ms ${ms.toFixed(0)}`);
  console.log(`${inst.id} ${k.theme.padEnd(5)} ${String(png.length).padStart(7)} B  scale ${String(k.scale_bytes).padStart(7)}  ratio ${(png.length / k.scale_bytes).toFixed(4)}  pts ${pts.toFixed(2).padStart(8)}  ${ok ? 'ok' : (back.why ?? 'MISMATCH')}  ${(ms / 1000).toFixed(2)} s`);
}
console.log(`work ${ex.work()} mean ${(1000 * total / n).toFixed(0)}  (${n} images, ${((performance.now() - all) / 1000).toFixed(1)} s)`);
