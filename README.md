# png-squeeze

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/competitions/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/Xyzar29/png-squeeze/rank.svg)](https://make.fun/competitions/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/Xyzar29/png-squeeze/reward.svg)](https://make.fun/competitions/png-squeeze-01-run-20261127)

A lossless PNG squeezer for the [make.fun competition "Squeeze screenshots into the smallest PNG, 27 November 2026"](https://make.fun/competitions/png-squeeze-01-run-20261127). One program, `main.ts`, reads each 1280x720 RGBA screenshot at `/input/<id>/image.png` and writes the smallest lossless PNG it can to `/output/<id>/image.png`. Every pixel decodes back exactly, a fully transparent pixel's colour too.

## How it squeezes

1. **Forms.** A palette (colour type 3, transparent entries first) when the image holds at most 256 colours; grey (0) or grey+alpha (4) when every pixel is grey; RGB (2) or RGBA (6) otherwise. A single fully transparent value no opaque pixel uses becomes a tRNS key instead of an alpha channel, dropping a channel.
2. **Filters.** Every filter choice is screened cheaply (fixed filters 0, 1, 2, 4, the minimum-sum heuristic, the fewest-distinct-pairs heuristic, and brute force per row), because the best choice varies by image: on an alpha image the unfiltered rows beat the minimum-sum rows by 17 KiB.
3. **DEFLATE.** A zopfli-style optimal parse: one global LZ77 match pass keeping, per position, the Pareto frontier of (length, distance) matches (the best distance for every length, as zopfli's sublen); a shortest-path parse under a cost model, iterated with length-limited Huffman lengths rebuilt from the parse's frequencies; each block emitted as the shorter of a dynamic and a static Huffman block. A plain zlib level 9 stream is also tried and the smaller PNG wins.

Deterministic: no wall clock, no randomness, no input-dependent timing, so two runs write byte-identical files. Budgeted by work, not by time: the match search is capped (128 chain hits, a match of 258 ends the search), three parse iterations, one deflate pass per surviving form. A set of eight screenshots takes about 45 s on one CPU, inside the 60 s wall.

## Run it

```sh
node main.ts
```

It reads `MAKEFUN_INPUT_DIR` (default `/input`) and writes `MAKEFUN_OUTPUT_DIR` (default `/output`). Local run on the kit's practice set:

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22, built-ins only, nothing installed.

## Results (practice set, kit scorer)

| | bytes | score |
| --- | --- | --- |
| Scale (kit's `scalePng`) | 582,079 | 666,667 |
| House baseline (fixed-paeth 1.0.0) | — | 420,399 |
| **This entry** | **537,130** | **721,147** |

8/8 instances answered, every output pixel-identical to its input (verified with an independent PIL decode). On two freshly drawn sets it scored 727,147 and 720,425.

## Referral

Built for make.fun — if you enter a bounty too, my referral link is https://make.fun/r/86zc8pnt (code `86zc8pnt`).

## License

MIT. See [LICENSE](LICENSE).
