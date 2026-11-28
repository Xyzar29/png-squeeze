// png-squeeze: squeeze 1280x720 RGBA screenshots into the smallest lossless PNG.
//
// One program, run as `node /bot/main.ts` on Node 22, built-ins only. It reads
// each instance at /input/<id>/image.png (or MAKEFUN_INPUT_DIR) and writes the
// squeezed PNG to /output/<id>/image.png (or MAKEFUN_OUTPUT_DIR), creating the
// output directory. Every pixel decodes back exactly, a fully transparent
// pixel's colour too.
//
// How it squeezes, in order of effect:
//   1. Forms: a palette (colour type 3, transparent entries first) when the
//      image holds at most 256 colours; grey (0) or grey+alpha (4) when every
//      pixel is grey; RGB (2) or RGBA (6) otherwise; a single fully transparent
//      value no opaque pixel uses becomes a tRNS key instead of an alpha
//      channel, dropping a channel.
//   2. Filters: every filter choice is screened cheaply (fixed filters 0, 1,
//      2, 4, the minimum-sum heuristic, the fewest-distinct-pairs heuristic,
//      and brute force per row), because the best choice varies by image: on
//      an alpha image the unfiltered rows beat the minimum-sum rows by 17 KiB.
//   3. DEFLATE: a zopfli-style optimal parse. One global LZ77 match pass keeps,
//      per position, the Pareto frontier of (length, distance) matches (the
//      best distance for every length, as zopfli's sublen); a shortest-path
//      parse under a cost model, iterated with length-limited Huffman lengths
//      rebuilt from the parse's frequencies; the block is emitted as the
//      shorter of a dynamic and a static Huffman block. A plain zlib level 9
//      stream is also tried and the smaller PNG wins.
//   4. Determinism: no wall clock, no randomness, no input-dependent timing;
//      two runs write byte-identical files.
//
// Budgeted by work, not by time: the match search is capped (128 chain hits,
// a match of 258 ends the search), three parse iterations, one deflate pass
// per surviving form. A set of eight 1280x720 screenshots takes about 45 s
// on one CPU, inside the 60 s wall.

import { deflateSync, inflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TABLE: Int32Array = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const ascii = (s: string): Uint8Array => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks: Array<[string, Uint8Array]>): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// ---- PNG decoder (reads the input screenshots; they arrive as stored type 6,
// but the decoder handles every colour type the scorer accepts) ----
type Decoded = { ok: true; width: number; height: number; rgba: Uint8Array } | { ok: false; why: string };

function decodePng(bytes: Uint8Array): Decoded {
  if (bytes.length < 8 || SIGNATURE.some((b, i) => bytes[i] !== b)) return { ok: false, why: 'bad signature' };
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header: { width: number; height: number; colourType: number } | null = null;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) return { ok: false, why: 'bytes after IEND' };
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return { ok: false, why: 'CRC ' + type };
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') ended = true;
    else return { ok: false, why: 'chunk ' + type };
  }
  if (header === null) return { ok: false, why: 'no IHDR' };
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  if (raw.length !== expected) return { ok: false, why: 'inflate len' };
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    if (palette === null) return { ok: false, why: 'palette without PLTE' };
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = palette[e * 3];
      rgba[d + 1] = palette[e * 3 + 1];
      rgba[d + 2] = palette[e * 3 + 2];
      rgba[d + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
  }
  return { ok: true, width, height, rgba };
}

// ---- Forms: what the image can be written as, losslessly ----
function wordsOf(rgba: Uint8Array): Uint32Array {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

type Colour = { rgba: number[]; word: number; count: number };

function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Colour[] | null } {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many
    ? null
    : [...counts.keys()].map((c) => {
        const b = new Uint8Array(Uint32Array.of(c).buffer);
        return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) as number };
      });
  return { opaque, grey, colours };
}

// The one fully transparent value (grey or RGB) the image may key by tRNS
// instead of an alpha channel: every pixel opaque or that exact value at
// alpha 0, and no opaque pixel of the same value. Null when there is none.
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function paletteOrder(colours: Colour[], order: string): Colour[] {
  const lum = (c: Colour): number => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

function paletteForm(
  rgba: Uint8Array,
  colours: Colour[],
  order: string,
): { plte: Uint8Array; trns: Uint8Array | null; indices: Uint8Array } {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]) as number;
  return { plte, trns, indices };
}

type Form = { colourType: number; bpp: number; samples: Uint8Array; plte: Uint8Array | null; trns: Uint8Array | null };

function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = ({ 0: 1, 2: 3, 4: 2, 6: 4 } as Record<number, number>)[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

// ---- Filters: each row's filter byte + filtered row ----
function filterFixed(samples: Uint8Array, width: number, height: number, bpp: number, type: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    raw[at] = type;
    filterRow(type, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

function filterMinsum(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      const s = signedSum(trial[t]);
      if (s < best) {
        best = s;
        type = t;
      }
    }
    raw[y * (stride + 1)] = type;
    raw.set(trial[type], y * (stride + 1) + 1);
  }
  return raw;
}

function filterPairs(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      let n = 0;
      const st = ++stamp;
      for (let i = 1; i < trial[t].length; i++) {
        const pair = (trial[t][i - 1] << 8) | trial[t][i];
        if (seen[pair] !== st) {
          seen[pair] = st;
          n++;
        }
      }
      if (n < best) {
        best = n;
        type = t;
      }
    }
    raw[y * (stride + 1)] = type;
    raw.set(trial[type], y * (stride + 1) + 1);
  }
  return raw;
}

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

// Brute force per row: each of the five filters compressed by zlib after the
// 32 KiB written before it, the smallest kept.
function filterBrute(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, (_, t) => {
    const r = new Uint8Array(stride + 1);
    r[0] = t;
    return r;
  });
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      const cost = deflateSync(
        trial[t],
        before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before },
      ).length;
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw[at] = type;
    raw.set(trial[type].subarray(1), at + 1);
  }
  return raw;
}

function chunkBytes(form: Form): number {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---- Optimal-parse DEFLATE (zopfli-style), written from the RFC 1951 spec ----
// Input: filtered scanline bytes. Output: a zlib stream.
// Pipeline: one global LZ77 match pass (hash chains), then optimal-parse DP
// passes under a cost model, iterated with length-limited Huffman lengths
// rebuilt from the parse's frequencies, then emission as dynamic (or static)
// blocks, the shorter of the two.

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Length symbol and extra bits for a match length 3..258 (symbols run to 285,
// so this must be 16-bit).
const LEN_SYM = new Uint16Array(259);
const LEN_EXT = new Uint8Array(259);
for (let s = 0; s < 29; s++) {
  const lo = LEN_BASE[s];
  const hi = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = lo; l <= hi; l++) {
    LEN_SYM[l] = 257 + s;
    LEN_EXT[l] = LEN_EXTRA[s];
  }
}
// Distance symbol and extra bits for a distance 1..32768.
const DIST_SYM = new Uint8Array(32769);
const DIST_EXT = new Uint8Array(32769);
for (let s = 0; s < 30; s++) {
  const lo = DIST_BASE[s];
  const hi = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  for (let d = lo; d <= hi; d++) {
    DIST_SYM[d] = s;
    DIST_EXT[d] = DIST_EXTRA[s];
  }
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---- LZ77 match finding ----
const HASH_BITS = 16;
const HASH_SIZE = 1 << HASH_BITS;
const MAX_CHAIN_DEFAULT = 128;
const GOOD_LEN_DEFAULT = 258;

function hash3(d: Uint8Array, i: number): number {
  return (((d[i] << 16) ^ (d[i + 1] << 8) ^ d[i + 2]) * 2654435761) >>> 16 & 0xffff;
}

// A second hash over four bytes, for long matches. A four-byte chain is far
// shorter than the three-byte chain for the same prefix, so walking it deeply
// is cheap and recovers the long matches a capped three-byte walk misses
// (the reason zopfli walks 8192 chain hits). Matches here are >= 4 bytes.
// Kept for the match finder but unused at the shipped settings (maxChain4 0):
// on these screenshots it saves ~2% of the bytes at 5-50x the match time.
function hash4(d: Uint8Array, i: number): number {
  const a = (d[i] << 8) | d[i + 1];
  const b = (d[i + 2] << 8) | d[i + 3];
  return (((a * 40503) ^ (b * 65599)) >>> 0) & 0xffff;
}

// Insert (len, dist) into the Pareto frontier held in `front` (pairs
// [len, dist]); returns the new frontier size. `fc` is the current size.
function frontierInsert(front: Int32Array, fc: number, len: number, dist: number): number {
  for (let k = 0; k < fc; k++) {
    if (front[k * 2] >= len && front[k * 2 + 1] <= dist) return fc; // dominated
  }
  let w = 0;
  for (let k = 0; k < fc; k++) {
    if (front[k * 2] <= len && front[k * 2 + 1] >= dist) continue; // dominated by the new pair
    front[w * 2] = front[k * 2];
    front[w * 2 + 1] = front[k * 2 + 1];
    w++;
  }
  if (w < 8) {
    front[w * 2] = len;
    front[w * 2 + 1] = dist;
    w++;
  }
  return w;
}

type Matches = { flen: Uint16Array; fdist: Int32Array; fcount: Uint8Array };

// For every position: the Pareto frontier of (length, distance) matches, up
// to four pairs: a pair is kept when no other pair is at least as long and at
// least as close. This is zopfli's sublen idea (the best distance for every
// length), kept as the few pairs the optimal parse actually needs. The first
// pair is the longest match, the last the closest.
function findMatches(data: Uint8Array, maxChain = MAX_CHAIN_DEFAULT, goodLen = GOOD_LEN_DEFAULT, maxChain4 = 0): Matches {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  const head4 = new Int32Array(HASH_SIZE).fill(-1);
  const prev4 = new Int32Array(n);
  const flen = new Uint16Array(4 * n);
  const fdist = new Int32Array(4 * n);
  const fcount = new Uint8Array(n);
  const front = new Int32Array(16); // scratch frontier for one position: pairs [len, dist]
  for (let i = 0; i < n; i++) {
    if (i + 3 > n) {
      prev[i] = -1;
      prev4[i] = -1;
      continue;
    }
    const maxLen = Math.min(258, n - i);
    let fc = 0; // frontier size
    let bestLen = 0;
    // Three-byte chain: capped, finds short and recent matches.
    {
      const h = hash3(data, i);
      let cand = head[h];
      let steps = 0;
      while (cand >= 0 && steps < maxChain) {
        const dist = i - cand;
        if (dist > 32768) break;
        if (bestLen < 3 || data[cand + bestLen] === data[i + bestLen]) {
          let len = 0;
          while (len < maxLen && data[cand + len] === data[i + len]) len++;
          if (len >= 3) {
            if (len > bestLen) bestLen = len;
            fc = frontierInsert(front, fc, len, dist);
            if (len >= goodLen && bestLen >= goodLen) break;
          }
        }
        cand = prev[cand];
        steps++;
      }
      prev[i] = head[h];
      head[h] = i;
    }
    // Four-byte chain: walked deeply, finds long matches far away. Only
    // worth it when the three-byte walk did not already find a long match.
    // Skipped entirely when maxChain4 is 0 (the shipped setting): the hash
    // and the chain updates would be wasted work at every position.
    if (maxChain4 > 0) {
      if (i + 4 <= n) {
        const h4 = hash4(data, i);
        if (bestLen < goodLen) {
          let cand = head4[h4];
          let steps = 0;
          while (cand >= 0 && steps < maxChain4) {
            const dist = i - cand;
            if (dist > 32768) break;
            // The hash only suggests a match; verify the four bytes first
            // (a collision would otherwise emit a bogus length-4 match).
            if (
              data[cand] === data[i] &&
              data[cand + 1] === data[i + 1] &&
              data[cand + 2] === data[i + 2] &&
              data[cand + 3] === data[i + 3]
            ) {
              let len = 4;
              while (len < maxLen && data[cand + len] === data[i + len]) len++;
              if (len > bestLen) bestLen = len;
              fc = frontierInsert(front, fc, len, dist);
              if (len >= goodLen) break;
            }
            cand = prev4[cand];
            steps++;
          }
        }
        prev4[i] = head4[h4];
        head4[h4] = i;
      } else {
        prev4[i] = -1;
      }
    }
    // Keep at most 4 pairs, sorted by len desc.
    if (fc > 1) {
      for (let a = 1; a < fc; a++) {
        const l = front[a * 2];
        const d = front[a * 2 + 1];
        let b = a - 1;
        while (b >= 0 && front[b * 2] < l) {
          front[(b + 1) * 2] = front[b * 2];
          front[(b + 1) * 2 + 1] = front[b * 2 + 1];
          b--;
        }
        front[(b + 1) * 2] = l;
        front[(b + 1) * 2 + 1] = d;
      }
    }
    const keep = Math.min(fc, 4);
    fcount[i] = keep;
    for (let k = 0; k < keep; k++) {
      flen[4 * i + k] = front[k * 2];
      fdist[4 * i + k] = front[k * 2 + 1];
    }
  }
  return { flen, fdist, fcount };
}

// ---- Length-limited Huffman ----
function buildLengths(freq: Uint32Array, maxBits: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const used: number[] = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) used.push(s);
  if (used.length === 0) return lengths;
  if (used.length === 1) {
    lengths[used[0]] = 1;
    return lengths;
  }
  const m = used.length;
  // Huffman tree by two queues over typed arrays: leaves 0..m-1 are the used
  // symbols (sorted by frequency), internal nodes m..2m-2 are merged pairs.
  const order = used.slice().sort((a, b) => freq[a] - freq[b] || a - b);
  const nodeFreq = new Float64Array(2 * m);
  const left = new Int32Array(2 * m).fill(-1);
  const right = new Int32Array(2 * m).fill(-1);
  for (let i = 0; i < m; i++) nodeFreq[i] = freq[order[i]];
  let qi = 0;
  let qn = m;
  let mi = 0;
  let mn = 0;
  const merged = new Int32Array(m);
  let next = m;
  while (qn - qi + mn - mi > 1) {
    const take = (): number => {
      const a = qi < qn ? qi : -1;
      const b = mi < mn ? merged[mi] : -1;
      if (a >= 0 && (b < 0 || nodeFreq[a] <= nodeFreq[b])) {
        qi++;
        return a;
      }
      mi++;
      return b;
    };
    const x = take();
    const y = take();
    nodeFreq[next] = nodeFreq[x] + nodeFreq[y];
    left[next] = x;
    right[next] = y;
    merged[mn++] = next;
    next++;
  }
  const root = mn > mi ? merged[mi] : qi;
  const blCount = new Int32Array(512);
  let maxDepth = 0;
  const stack = new Int32Array(2 * m);
  const dstack = new Int32Array(2 * m);
  let sp = 0;
  stack[sp] = root;
  dstack[sp] = 0;
  sp++;
  while (sp > 0) {
    sp--;
    const node = stack[sp];
    const depth = dstack[sp];
    if (node < m) {
      lengths[order[node]] = depth;
      blCount[depth]++;
      if (depth > maxDepth) maxDepth = depth;
    } else {
      stack[sp] = left[node];
      dstack[sp] = depth + 1;
      sp++;
      stack[sp] = right[node];
      dstack[sp] = depth + 1;
      sp++;
    }
  }
  if (maxDepth <= maxBits) return lengths;
  // Length limiting by split/merge: shorten the deepest codes and split a
  // long code to keep the Kraft sum, then reassign lengths by frequency order.
  while (maxDepth > maxBits) {
    blCount[maxDepth] -= 2;
    blCount[maxDepth - 1] += 1;
    let bits = maxBits - 1;
    while (blCount[bits] === 0) bits--;
    blCount[bits] -= 1;
    blCount[bits + 1] += 2;
    while (maxDepth > 0 && blCount[maxDepth] === 0) maxDepth--;
  }
  lengths.fill(0);
  const byFreq = used.slice().sort((a, b) => freq[b] - freq[a] || a - b);
  let k = 0;
  for (let d = 1; d <= maxBits; d++) {
    for (let j = 0; j < blCount[d]; j++) lengths[byFreq[k++]] = d;
  }
  return lengths;
}

function canonicalCodes(lengths: Uint8Array): Uint32Array {
  const n = lengths.length;
  const codes = new Uint32Array(n);
  const blCount = new Int32Array(16);
  for (let s = 0; s < n; s++) if (lengths[s] > 0) blCount[lengths[s]]++;
  const next = new Uint32Array(16);
  let code = 0;
  for (let d = 1; d < 16; d++) {
    code = (code + blCount[d - 1]) << 1;
    next[d] = code;
  }
  for (let s = 0; s < n; s++) {
    const len = lengths[s];
    if (len > 0) {
      // Reverse bits: DEFLATE packs Huffman codes most-significant bit first.
      let c = next[len]++;
      let r = 0;
      for (let i = 0; i < len; i++) {
        r = (r << 1) | (c & 1);
        c >>>= 1;
      }
      codes[s] = r;
    }
  }
  return codes;
}

// ---- Bit writer ----
class BitWriter {
  bytes: number[] = [];
  bitbuf = 0;
  bitcnt = 0;
  write(bits: number, len: number): void {
    this.bitbuf |= (bits & ((1 << len) - 1)) << this.bitcnt;
    this.bitcnt += len;
    while (this.bitcnt >= 8) {
      this.bytes.push(this.bitbuf & 0xff);
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  writeCode(code: number, len: number): void {
    this.write(code, len);
  }
  totalBits(): number {
    return this.bytes.length * 8 + this.bitcnt;
  }
  // Append another writer's bits (which start at a byte boundary) after ours.
  append(other: BitWriter): void {
    for (const b of other.bytes) this.write(b, 8);
    if (other.bitcnt > 0) this.write(other.bitbuf, other.bitcnt);
  }
  align(): void {
    if (this.bitcnt > 0) {
      this.bytes.push(this.bitbuf & 0xff);
      this.bitbuf = 0;
      this.bitcnt = 0;
    }
  }
  result(): Uint8Array {
    this.align();
    return Uint8Array.from(this.bytes);
  }
}

// ---- Optimal parse ----
// Cost model arrays: litCost[s] bits for literal/length symbol s (0..287),
// distCost[d] bits for distance d (1..32768), lenCost[l] bits for a match of
// length l (length symbol + extra bits).
type CostModel = { litCost: Float64Array; distCost: Float64Array; lenCost: Float64Array };

function makeCostModel(litLengths: Uint8Array, distLengths: Uint8Array): CostModel {
  const litCost = new Float64Array(288);
  for (let s = 0; s < 288; s++) litCost[s] = litLengths[s] === 0 ? Infinity : litLengths[s];
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    const s = DIST_SYM[d];
    distCost[d] = distLengths[s] === 0 ? Infinity : distLengths[s] + DIST_EXT[d];
  }
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const s = LEN_SYM[l];
    lenCost[l] = litLengths[s] === 0 ? Infinity : litLengths[s] + LEN_EXT[l];
  }
  return { litCost, distCost, lenCost };
}

// Candidate lengths for a match of max length L: the largest length in each
// length-code bucket (same symbol cost, furthest reach), i.e. at most 29.
function matchLengths(L: number, out: Int16Array): number {
  let k = 0;
  for (let s = 0; s < 29; s++) {
    const hi = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
    const l = Math.min(L, hi);
    if (l >= LEN_BASE[s] && l >= 3) out[k++] = l;
  }
  return k;
}

type Parse = {
  ops: number[];
  lits: number[];
  dists: number[];
  freqLit: Uint32Array;
  freqDist: Uint32Array;
  bits: number;
};

// Parse data[lo, hi) with the cost model. Symbols: op[i] = 0 literal
// (lit[i] = byte), 1 match (lit[i] = length, dist[i] = distance).
function optimalParse(data: Uint8Array, lo: number, hi: number, matches: Matches, model: CostModel): Parse {
  const n = hi - lo;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const from = new Int32Array(n + 1);
  const mlen = new Int16Array(n + 1);
  const mdist = new Int32Array(n + 1);
  cost[0] = 0;
  const cand = new Int16Array(29);
  const { litCost, distCost, lenCost } = model;
  const { flen, fdist, fcount } = matches;
  for (let i = 0; i < n; i++) {
    const ci = cost[i];
    if (ci === Infinity) continue;
    const p = lo + i;
    const lit = ci + litCost[data[p]];
    if (lit < cost[i + 1]) {
      cost[i + 1] = lit;
      from[i + 1] = i;
      mlen[i + 1] = 0;
    }
    const remain = n - i; // a match may not run past this block's end
    const fc = fcount[p];
    for (let f = 0; f < fc; f++) {
      const L = Math.min(flen[4 * p + f], remain);
      const D = fdist[4 * p + f];
      if (L < 3) continue;
      const dc = distCost[D];
      if (dc === Infinity) continue;
      const k = matchLengths(L, cand);
      for (let j = 0; j < k; j++) {
        const l = cand[j];
        const c = ci + lenCost[l] + dc;
        if (c < cost[i + l]) {
          cost[i + l] = c;
          from[i + l] = i;
          mlen[i + l] = l;
          mdist[i + l] = D;
        }
      }
    }
  }
  // Walk back.
  const ops: number[] = [];
  const lits: number[] = [];
  const distArr: number[] = [];
  const freqLit = new Uint32Array(288);
  const freqDist = new Uint32Array(32);
  let j = n;
  while (j > 0) {
    const i = from[j];
    const l = mlen[j];
    if (l === 0) {
      ops.push(0);
      lits.push(data[lo + i]);
      distArr.push(0);
      freqLit[data[lo + i]]++;
    } else {
      ops.push(1);
      lits.push(l);
      distArr.push(mdist[j]);
      freqLit[LEN_SYM[l]]++;
      freqDist[DIST_SYM[mdist[j]]]++;
    }
    j = i;
  }
  ops.reverse();
  lits.reverse();
  distArr.reverse();
  return { ops, lits, dists: distArr, freqLit, freqDist, bits: cost[n] };
}

const FIXED_LIT = new Uint8Array(288);
for (let s = 0; s < 288; s++) FIXED_LIT[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;
const FIXED_DIST = new Uint8Array(32).fill(5);

// ---- Emission ----
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

type HeaderPlan = { hlit: number; hdist: number; hclen: number; rle: Array<[number, number, number]>; clLengths: Uint8Array };

// The dynamic block header's plan: trimmed HLIT/HDIST, the RLE of the code
// lengths and the code-length code's lengths.
function headerPlan(litLengths: Uint8Array, distLengths: Uint8Array): HeaderPlan {
  let hlit = 257;
  for (let s = 287; s >= 257; s--) {
    if (litLengths[s] > 0) {
      hlit = s + 1;
      break;
    }
  }
  let hdist = 1;
  for (let s = 31; s >= 1; s--) {
    if (distLengths[s] > 0) {
      hdist = s + 1;
      break;
    }
  }
  const lens: number[] = [];
  for (let s = 0; s < hlit; s++) lens.push(litLengths[s]);
  for (let s = 0; s < hdist; s++) lens.push(distLengths[s]);
  const clFreq = new Uint32Array(19);
  const rle: Array<[number, number, number]> = [];
  let i = 0;
  while (i < lens.length) {
    const v = lens[i];
    let run = 1;
    while (i + run < lens.length && lens[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        rle.push([18, take - 11, 7]);
        clFreq[18]++;
        r -= take;
      }
      if (r >= 3) {
        rle.push([17, r - 3, 3]);
        clFreq[17]++;
        r = 0;
      }
      while (r-- > 0) {
        rle.push([0, 0, 0]);
        clFreq[0]++;
      }
    } else {
      rle.push([v, 0, 0]);
      clFreq[v]++;
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        rle.push([16, take - 3, 2]);
        clFreq[16]++;
        r -= take;
      }
      while (r-- > 0) {
        rle.push([v, 0, 0]);
        clFreq[v]++;
      }
    }
    i += run;
  }
  const clLengths = buildLengths(clFreq, 7);
  let hclen = 4;
  for (let k = 18; k >= 4; k--) {
    if (clLengths[CL_ORDER[k]] > 0) {
      hclen = k + 1;
      break;
    }
  }
  return { hlit, hdist, hclen, rle, clLengths };
}

function headerBits(plan: HeaderPlan): number {
  let bits = 5 + 5 + 4 + plan.hclen * 3;
  for (const [sym, , ebits] of plan.rle) bits += plan.clLengths[sym] + ebits;
  return bits;
}

// A block's lengths need at least one dist code and two lit codes to be valid.
function fixLengths(litLengths: Uint8Array, distLengths: Uint8Array, freqDist: Uint32Array): void {
  let anyDist = false;
  for (let s = 0; s < 32; s++) {
    if (freqDist[s] > 0) {
      anyDist = true;
      break;
    }
  }
  if (!anyDist) distLengths[0] = 1;
  let usedLit = 0;
  let firstLit = -1;
  for (let s = 0; s < 288; s++) {
    if (litLengths[s] > 0) {
      usedLit++;
      if (firstLit < 0) firstLit = s;
    }
  }
  if (usedLit === 1) {
    const dummy = firstLit === 0 ? 1 : 0;
    litLengths[dummy] = 1;
  }
}

// Bits of encoding one block from its symbol frequencies (the cheaper of a
// dynamic and a static block, header included, end symbol counted once).
function segmentBits(freqLit: Uint32Array, freqDist: Uint32Array): number {
  const fl = freqLit.slice();
  fl[256] = 1;
  const litLengths = buildLengths(fl, 15);
  const distLengths = buildLengths(freqDist, 15);
  fixLengths(litLengths, distLengths, freqDist);
  let dyn = 0;
  for (let s = 0; s < 288; s++) dyn += fl[s] * litLengths[s];
  for (let s = 0; s < 32; s++) dyn += freqDist[s] * distLengths[s];
  dyn += headerBits(headerPlan(litLengths, distLengths));
  let st = 0;
  for (let s = 0; s < 288; s++) st += fl[s] * FIXED_LIT[s];
  for (let s = 0; s < 32; s++) st += freqDist[s] * FIXED_DIST[s];
  return Math.min(dyn, st) + 3; // + BFINAL/BTYPE
}

function emitDynamic(w: BitWriter, parse: Parse, litLengths: Uint8Array, distLengths: Uint8Array): void {
  const { ops, lits, dists } = parse;
  const plan = headerPlan(litLengths, distLengths);
  const clCodes = canonicalCodes(plan.clLengths);
  w.write(plan.hlit - 257, 5);
  w.write(plan.hdist - 1, 5);
  w.write(plan.hclen - 4, 4);
  for (let k = 0; k < plan.hclen; k++) w.write(plan.clLengths[CL_ORDER[k]], 3);
  for (const [sym, extra, ebits] of plan.rle) {
    w.writeCode(clCodes[sym], plan.clLengths[sym]);
    if (ebits > 0) w.write(extra, ebits);
  }
  const litCodes = canonicalCodes(litLengths);
  const distCodes = canonicalCodes(distLengths);
  for (let k = 0; k < ops.length; k++) {
    if (ops[k] === 0) {
      const s = lits[k];
      w.writeCode(litCodes[s], litLengths[s]);
    } else {
      const l = lits[k];
      const d = dists[k];
      const ls = LEN_SYM[l];
      w.writeCode(litCodes[ls], litLengths[ls]);
      if (LEN_EXT[l] > 0) w.write(l - LEN_BASE[ls - 257], LEN_EXT[l]);
      const ds = DIST_SYM[d];
      w.writeCode(distCodes[ds], distLengths[ds]);
      if (DIST_EXT[d] > 0) w.write(d - DIST_BASE[ds], DIST_EXT[d]);
    }
  }
  w.writeCode(litCodes[256], litLengths[256]);
}

function emitStatic(w: BitWriter, parse: Parse): void {
  const litCodes = canonicalCodes(FIXED_LIT);
  const distCodes = canonicalCodes(FIXED_DIST);
  const { ops, lits, dists } = parse;
  for (let k = 0; k < ops.length; k++) {
    if (ops[k] === 0) {
      const s = lits[k];
      w.writeCode(litCodes[s], FIXED_LIT[s]);
    } else {
      const l = lits[k];
      const d = dists[k];
      const ls = LEN_SYM[l];
      w.writeCode(litCodes[ls], FIXED_LIT[ls]);
      if (LEN_EXT[l] > 0) w.write(l - LEN_BASE[ls - 257], LEN_EXT[l]);
      const ds = DIST_SYM[d];
      w.writeCode(distCodes[ds], 5);
      if (DIST_EXT[d] > 0) w.write(d - DIST_BASE[ds], DIST_EXT[d]);
    }
  }
  w.writeCode(litCodes[256], 7);
}

// One block [lo, hi): iterate parse -> lengths -> parse, then emit dynamic
// and static into scratch writers and append the shorter (in bits) to the
// shared writer, so blocks continue mid-byte as DEFLATE requires.
function compressBlock(
  data: Uint8Array,
  lo: number,
  hi: number,
  matches: Matches,
  iterations: number,
  isLast: boolean,
  out: BitWriter,
): void {
  // Iteration 1 uses fixed-Huffman costs.
  let model = makeCostModel(FIXED_LIT, FIXED_DIST);
  let parse = optimalParse(data, lo, hi, matches, model);
  let litLengths: Uint8Array | null = null;
  let distLengths: Uint8Array | null = null;
  for (let it = 1; it < iterations; it++) {
    parse.freqLit[256] = 1; // the end-of-block symbol, emitted once per block
    litLengths = buildLengths(parse.freqLit, 15);
    distLengths = buildLengths(parse.freqDist, 15);
    fixLengths(litLengths, distLengths, parse.freqDist);
    model = makeCostModel(litLengths, distLengths);
    parse = optimalParse(data, lo, hi, matches, model);
  }
  if (litLengths === null || distLengths === null) {
    parse.freqLit[256] = 1;
    litLengths = buildLengths(parse.freqLit, 15);
    distLengths = buildLengths(parse.freqDist, 15);
    fixLengths(litLengths, distLengths, parse.freqDist);
  }
  // Emit dynamic.
  const wd = new BitWriter();
  wd.write(isLast ? 1 : 0, 1);
  wd.write(2, 2);
  emitDynamic(wd, parse, litLengths, distLengths);
  // Emit static.
  const ws = new BitWriter();
  ws.write(isLast ? 1 : 0, 1);
  ws.write(1, 2);
  emitStatic(ws, parse);
  out.append(wd.totalBits() <= ws.totalBits() ? wd : ws);
}

// Adaptive block splitting on a global parse: split the symbol sequence at
// row boundaries where doing so saves bits. Greedy and recursive, in the
// manner of zopfli's block splitter. Returns byte offsets [0, ..., n].
function adaptiveSplits(parse: Parse, rowLen: number, maxSplits = 15): number[] {
  const { ops, lits, dists } = parse;
  const m = ops.length;
  const pos = new Int32Array(m + 1);
  for (let i = 0; i < m; i++) pos[i + 1] = pos[i] + (ops[i] === 0 ? 1 : lits[i]);
  const n = pos[m];
  const step = 8 * rowLen;
  const cand = [0];
  for (let i = 1; i < m; i++) {
    if (pos[i] % step === 0) cand.push(i);
  }
  cand.push(m);
  if (cand.length < 3) return [0, n];
  const rangeFreq = (a: number, b: number): [Uint32Array, Uint32Array] => {
    const fl = new Uint32Array(288);
    const fd = new Uint32Array(32);
    for (let i = a; i < b; i++) {
      if (ops[i] === 0) fl[lits[i]]++;
      else {
        fl[LEN_SYM[lits[i]]]++;
        fd[DIST_SYM[dists[i]]]++;
      }
    }
    return [fl, fd];
  };
  const splits: number[] = [];
  const splitRange = (a: number, b: number): void => {
    if (splits.length >= maxSplits) return;
    if (b - a < 2) return;
    const [flT, fdT] = rangeFreq(a, b);
    const whole = segmentBits(flT, fdT);
    const flL = new Uint32Array(288);
    const fdL = new Uint32Array(32);
    const flR = flT.slice();
    const fdR = fdT.slice();
    let bestC = -1;
    let bestSave = 0;
    for (let c = a + 1; c < b; c++) {
      const i = c - 1;
      if (ops[i] === 0) {
        flL[lits[i]]++;
        flR[lits[i]]--;
      } else {
        flL[LEN_SYM[lits[i]]]++;
        flR[LEN_SYM[lits[i]]]--;
        fdL[DIST_SYM[dists[i]]]++;
        fdR[DIST_SYM[dists[i]]]--;
      }
      if (pos[c] % step !== 0) continue;
      const save = whole - (segmentBits(flL, fdL) + segmentBits(flR, fdR));
      if (save > bestSave) {
        bestSave = save;
        bestC = c;
      }
    }
    if (bestC < 0) return;
    splits.push(bestC);
    splitRange(a, bestC);
    splitRange(bestC, b);
  };
  splitRange(0, m);
  splits.sort((a, b) => a - b);
  const bounds = [0];
  for (const s of splits) bounds.push(pos[s]);
  bounds.push(n);
  return bounds;
}

type DeflateOpts = { iterations?: number; blockRows?: number; rowLen?: number; split?: string; maxSplits?: number; maxChain?: number; goodLen?: number; maxChain4?: number };

// Full zlib stream. The shipped settings: 3 iterations, one block, chain 128,
// a match of 258 ends the search, no four-byte chain.
function deflateOptimal(data: Uint8Array, opts: DeflateOpts = {}): Uint8Array {
  const iterations = opts.iterations ?? 3;
  if (data.length === 0) {
    // One empty fixed block: BFINAL=1, BTYPE=01, end symbol 256 (7-bit code 0).
    const w = new BitWriter();
    w.write(1, 1);
    w.write(1, 2);
    w.write(0, 7);
    const parts = w.result();
    const out = new Uint8Array(2 + parts.length + 4);
    out[0] = 0x78;
    out[1] = 0x9c;
    out.set(parts, 2);
    new DataView(out.buffer).setUint32(2 + parts.length, 1);
    return out;
  }
  const matches = findMatches(data, opts.maxChain ?? MAX_CHAIN_DEFAULT, opts.goodLen ?? GOOD_LEN_DEFAULT, opts.maxChain4 ?? 0);
  const blocks: Array<[number, number]> = [];
  if (opts.split === 'adaptive' && opts.rowLen) {
    // One global parse, split it adaptively, then re-parse each block with
    // the block's own cost model.
    let model = makeCostModel(FIXED_LIT, FIXED_DIST);
    let parse = optimalParse(data, 0, data.length, matches, model);
    for (let it = 1; it < 2; it++) {
      parse.freqLit[256] = 1;
      const ll = buildLengths(parse.freqLit, 15);
      const dl = buildLengths(parse.freqDist, 15);
      fixLengths(ll, dl, parse.freqDist);
      model = makeCostModel(ll, dl);
      parse = optimalParse(data, 0, data.length, matches, model);
    }
    const bounds = adaptiveSplits(parse, opts.rowLen, opts.maxSplits ?? 15);
    for (let k = 0; k + 1 < bounds.length; k++) blocks.push([bounds[k], bounds[k + 1]]);
  } else if (opts.blockRows && opts.rowLen) {
    const blockBytes = opts.blockRows * opts.rowLen;
    for (let lo = 0; lo < data.length; lo += blockBytes) {
      blocks.push([lo, Math.min(data.length, lo + blockBytes)]);
    }
  } else blocks.push([0, data.length]);
  const w = new BitWriter();
  const blockIterations = opts.split === 'adaptive' ? 2 : iterations;
  blocks.forEach(([lo, hi], k) => compressBlock(data, lo, hi, matches, blockIterations, k === blocks.length - 1, w));
  const parts = w.result();
  const out = new Uint8Array(2 + 4 + parts.length);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(parts, 2);
  new DataView(out.buffer).setUint32(2 + parts.length, adler32(data));
  return out;
}

// ---- The squeeze: pick the best form and filter, then the best deflate ----
function compress(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const forms = formsOf(rgba);
  // Screen every form and every filter choice cheaply. A fixed filter, the
  // minimum-sum heuristic and the fewest-pairs heuristic are cheap to build;
  // zlib level 1 screens them in milliseconds and ranks the same as level 6
  // (checked on the practice set). A choice the screen misses can cost far
  // more than the screen saves: on an alpha image the unfiltered rows beat
  // the minimum-sum rows by 17 KiB. Brute force costs five zlib runs a row,
  // so it is screened only for the forms that survive the cheap screen.
  const cheap: Array<number | string> = [0, 1, 2, 4, 'minsum', 'pairs'];
  const filterFns: Record<string, (s: Uint8Array, w: number, h: number, b: number) => Uint8Array> = {
    minsum: filterMinsum,
    pairs: filterPairs,
  };
  type Screened = { form: Form; choice: number | string; raw: Uint8Array; bytes: number };
  const screened: Screened[] = forms.map((form) => {
    const chunks = chunkBytes(form);
    let best: Screened | null = null;
    for (const choice of cheap) {
      const raw =
        typeof choice === 'number'
          ? filterFixed(form.samples, width, height, form.bpp, choice)
          : filterFns[choice](form.samples, width, height, form.bpp);
      const bytes = deflateSync(raw, { level: 1 }).length + chunks;
      if (best === null || bytes < best.bytes) best = { form, choice, raw, bytes };
    }
    return best as Screened;
  });
  screened.sort((a, b) => a.bytes - b.bytes);
  // Brute force (five zlib runs a row) goes to the winning form and to any
  // palette runner-up (one byte a pixel, so its brute force is cheap). A
  // channels runner-up keeps its cheap-screen winner.
  const survivors = screened.filter((s, i) => i === 0 || s.bytes < screened[0].bytes * 1.05);
  for (const s of survivors) {
    if (s !== screened[0] && s.form.bpp !== 1) continue;
    const raw = filterBrute(s.form.samples, width, height, s.form.bpp);
    const bytes = deflateSync(raw, { level: 1 }).length + chunkBytes(s.form);
    if (bytes < s.bytes) {
      s.choice = 'brute';
      s.raw = raw;
      s.bytes = bytes;
    }
  }
  // The full treatment: zlib level 9 and the optimal-parse deflate on each
  // survivor's best filtered rows; the smallest PNG wins.
  let bestPng: Uint8Array | null = null;
  for (const s of survivors) {
    const candidates = [deflateSync(s.raw, { level: 9 }), deflateOptimal(s.raw, {})];
    for (const z of candidates) {
      const png = pngOfForm(width, height, s.form, z);
      if (bestPng === null || png.length < bestPng.length) bestPng = png;
    }
  }
  return bestPng as Uint8Array;
}

// ---- Entry point ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const input = new Uint8Array(readFileSync(join(I, id, 'image.png')));
  const img = decodePng(input);
  if (!img.ok) throw new Error(id + ' decode: ' + img.why);
  const png = compress(img.rgba, img.width, img.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), png);
}
