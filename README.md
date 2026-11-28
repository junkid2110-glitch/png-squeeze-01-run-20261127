# png-squeeze-01-run-20261127

[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/junkid2110-glitch/png-squeeze-01-run-20261127/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/junkid2110-glitch/png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

A lossless PNG re-encoder for screenshots: every pixel decodes back exactly, in as few bytes as it can find, in pure
Node 22 with one WebAssembly module (`squeeze.wasm`, Rust, `wasm/src`).

- **The smallest exact form.** A palette when the image has at most 256 colours (by luminance and by count, the
  transparent entries first so tRNS stays short), grey or grey with alpha when every pixel is grey, RGB with a tRNS key
  when one fully transparent value stands alone, RGBA otherwise.
- **Filters chosen in strips.** Every row is costed under each of the five filters by a fast lazy-match estimate, and a
  Viterbi pass over the rows picks a filter per strip with a penalty for each switch (a switch breaks the matches
  against the row above). Those plans, per-row brute force (with and without hysteresis) and the minimum-sum
  heuristic are ranked by a deeper whole-image estimate; the winner goes to the optimal parser.
- **Optimal parsing.** A binary-tree match finder lists each position's matches of rising length plus the pixel to
  the left and the row above; long runs at those distances collapse to one full-length choice per position. A
  shortest-path pass prices every length at the cheapest distance that reaches it, under a cost model taken from the
  previous pass, iterated with patience and model blending.
- **Blocks where the statistics change.** The stream is split at row boundaries where a split pays in exact Huffman
  and header bits; each block is parsed again under its own model, then the split is redone once.
- **Exact codes.** Length-limited Huffman codes by package-merge, and each block's header with the cheapest run-length
  coding of its code lengths (fixed codes when they are smaller).
- **Checked before it is written.** `main.ts` decodes every PNG it writes and compares all four channels of every
  pixel; on any difference it writes a plain RGBA Paeth PNG instead.
- **Deterministic, bounded work.** No clock, no randomness: heavier images get shallower searches and one split round,
  decided from the image's own estimate.

Build the module: `cd wasm && cargo build --release && cp target/wasm32-unknown-unknown/release/squeeze.wasm ..`

## Run it

```sh
MAKEFUN_INPUT_DIR=./input MAKEFUN_OUTPUT_DIR=./output node main.ts
```

Each `./input/<id>/image.png` becomes `./output/<id>/image.png`. `tools/bench.mjs <kit>` scores the kit's practice set
locally.

## License

MIT
