import type { GaussianSplatData } from '../types/dataset';

const SPZ_MAGIC = 0x5053474e; // 'NGSP' little-endian
const SH_C0 = 0.28209479177387814;
const COLOR_SCALE = 0.15;

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function invSigmoid(y: number): number {
  const clamped = Math.min(1 - 1e-6, Math.max(1e-6, y));
  return Math.log(clamped / (1 - clamped));
}

function shDimForDegree(degree: number): number {
  switch (degree) {
    case 0:
      return 0;
    case 1:
      return 3;
    case 2:
      return 8;
    case 3:
      return 15;
    default:
      return 0;
  }
}

function isGzip(bytes: Uint8Array): boolean {
  return bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

async function gunzipBytes(bytes: Uint8Array): Promise<Uint8Array> {
  if (!isGzip(bytes)) {
    return bytes;
  }
  if (typeof DecompressionStream !== 'undefined') {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const stream = new Blob([copy]).stream().pipeThrough(new DecompressionStream('gzip'));
    const ab = await new Response(stream).arrayBuffer();
    return new Uint8Array(ab);
  }
  // Node.js fallback for unit testing if DecompressionStream is unavailable
  const dynamicImport = new Function('m', 'return import(m)') as (m: string) => Promise<{
    gunzipSync: (buf: Uint8Array) => Uint8Array;
  }>;
  const zlib = await dynamicImport('node:zlib');
  return new Uint8Array(zlib.gunzipSync(bytes));
}

async function gzipBytes(bytes: Uint8Array): Promise<Uint8Array> {
  if (typeof CompressionStream !== 'undefined') {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const stream = new Blob([copy]).stream().pipeThrough(new CompressionStream('gzip'));
    const ab = await new Response(stream).arrayBuffer();
    return new Uint8Array(ab);
  }
  const dynamicImport = new Function('m', 'return import(m)') as (m: string) => Promise<{
    gzipSync: (buf: Uint8Array) => Uint8Array;
  }>;
  const zlib = await dynamicImport('node:zlib');
  return new Uint8Array(zlib.gzipSync(bytes));
}

function readInt24LE(bytes: Uint8Array, offset: number): number {
  let val = bytes[offset] | (bytes[offset + 1] << 8) | (bytes[offset + 2] << 16);
  if (val & 0x800000) {
    val |= ~0xffffff;
  }
  return val;
}

function writeInt24LE(bytes: Uint8Array, offset: number, value: number): void {
  const clamped = Math.max(-0x800000, Math.min(0x7fffff, Math.round(value)));
  bytes[offset] = clamped & 0xff;
  bytes[offset + 1] = (clamped >> 8) & 0xff;
  bytes[offset + 2] = (clamped >> 16) & 0xff;
}

/**
 * Pure TypeScript SPZ (Niantic / Scaniverse 3DGS format) v1/v2/v3 decoder.
 * Decodes gzip-compressed or raw uncompressed SPZ buffers into standard Float32Arrays
 * consumable by both WebGPU TSL SplatMesh and Spark.js.
 */
export async function parseSpz(
  input: ArrayBuffer | Uint8Array,
  fileName = 'scene.spz',
  worldUp: 'y' | 'z' = 'y',
): Promise<GaussianSplatData> {
  const rawInput = input instanceof Uint8Array ? input : new Uint8Array(input);
  const raw = await gunzipBytes(rawInput);

  if (raw.byteLength < 16) {
    throw new Error(`SPZ buffer too small (${raw.byteLength} bytes)`);
  }

  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== SPZ_MAGIC) {
    throw new Error(`Invalid SPZ magic: 0x${magic.toString(16)} (expected 0x${SPZ_MAGIC.toString(16)})`);
  }

  const version = view.getUint32(4, true);
  if (version < 1 || version > 3) {
    throw new Error(`Unsupported SPZ version: ${version}`);
  }

  const numPoints = view.getUint32(8, true);
  const shDegree = raw[12];
  const fractionalBits = raw[13];
  // raw[14] = flags (bit 0 = antialiased), raw[15] = reserved

  let offset = 16;
  const positions = new Float32Array(numPoints * 3);
  const opacities = new Float32Array(numPoints);
  const colors = new Float32Array(numPoints * 3);
  const scales = new Float32Array(numPoints * 3);
  const rotations = new Float32Array(numPoints * 4);

  // 1. Positions
  if (version === 1) {
    // Float16 x 3 per point
    for (let i = 0; i < numPoints * 3; i++) {
      const h = view.getUint16(offset, true);
      offset += 2;
      positions[i] = float16ToFloat32(h);
    }
  } else {
    // 24-bit fixed-point signed integer with fractionalBits
    const invScale = 1.0 / (1 << fractionalBits);
    for (let i = 0; i < numPoints * 3; i++) {
      positions[i] = readInt24LE(raw, offset) * invScale;
      offset += 3;
    }
  }

  // 2. Alpha (uint8 -> [0, 1] linear opacity directly in SPZ)
  for (let i = 0; i < numPoints; i++) {
    opacities[i] = raw[offset++] / 255.0;
  }

  // 3. Colors (uint8 DC SH scaled by COLOR_SCALE = 0.15)
  for (let i = 0; i < numPoints * 3; i++) {
    const sh0 = (raw[offset++] / 255.0 - 0.5) / COLOR_SCALE;
    colors[i] = Math.min(1, Math.max(0, 0.5 + SH_C0 * sh0));
  }

  // 4. Scales (uint8 log scale: logScale = raw / 16.0 - 10.0)
  for (let i = 0; i < numPoints * 3; i++) {
    const logScale = raw[offset++] / 16.0 - 10.0;
    scales[i] = Math.exp(logScale);
  }

  // 5. Rotations
  if (version <= 2) {
    // 3 bytes: quantized xyz in [-1, 1], w reconstructed as sqrt(max(0, 1 - |xyz|^2))
    for (let i = 0; i < numPoints; i++) {
      const x = raw[offset++] / 127.5 - 1.0;
      const y = raw[offset++] / 127.5 - 1.0;
      const z = raw[offset++] / 127.5 - 1.0;
      const wSq = Math.max(0, 1.0 - (x * x + y * y + z * z));
      const w = Math.sqrt(wSq);
      const len = Math.hypot(x, y, z, w) || 1;
      rotations[i * 4 + 0] = x / len;
      rotations[i * 4 + 1] = y / len;
      rotations[i * 4 + 2] = z / len;
      rotations[i * 4 + 3] = w / len;
    }
  } else {
    // Version 3: 4 bytes smallest-three quaternion encoding (uint32 LE)
    const invSqrt2 = Math.SQRT1_2;
    for (let i = 0; i < numPoints; i++) {
      const packed = view.getUint32(offset, true);
      offset += 4;
      const iLargest = (packed >>> 30) & 3;
      const comps = [0, 0, 0, 0];
      let sumSq = 0;
      let shift = 0;
      for (let k = 0; k < 4; k++) {
        if (k === iLargest) continue;
        const mag = ((packed >>> shift) & 0x1ff) / 511.0;
        const neg = ((packed >>> (shift + 9)) & 1) === 1;
        const v = (neg ? -1 : 1) * mag * invSqrt2;
        comps[k] = v;
        sumSq += v * v;
        shift += 10;
      }
      comps[iLargest] = Math.sqrt(Math.max(0, 1 - sumSq));
      rotations[i * 4 + 0] = comps[0];
      rotations[i * 4 + 1] = comps[1];
      rotations[i * 4 + 2] = comps[2];
      rotations[i * 4 + 3] = comps[3];
    }
  }

  // 6. Optional higher-order SH coefficients
  const shCoeffsPerChannel = shDimForDegree(shDegree);
  let shRest: Float32Array | undefined;
  if (shCoeffsPerChannel > 0 && offset < raw.byteLength) {
    const totalSh = numPoints * shCoeffsPerChannel * 3;
    shRest = new Float32Array(totalSh);
    const available = Math.min(totalSh, raw.byteLength - offset);
    for (let i = 0; i < available; i++) {
      shRest[i] = (raw[offset++] - 128) / 128.0;
    }
  }

  if (worldUp === 'z') {
    // Convert Z-up positions (x, y, z) -> Three.js Y-up (x, z, -y)
    // and premultiply quaternion by -90 deg X rotation q = [-sqrt(0.5), 0, 0, sqrt(0.5)]
    const s = Math.SQRT1_2;
    for (let i = 0; i < numPoints; i++) {
      const pIdx = i * 3;
      const py = positions[pIdx + 1];
      const pz = positions[pIdx + 2];
      positions[pIdx + 1] = pz;
      positions[pIdx + 2] = -py;

      const qIdx = i * 4;
      const qx = rotations[qIdx + 0];
      const qy = rotations[qIdx + 1];
      const qz = rotations[qIdx + 2];
      const qw = rotations[qIdx + 3];
      rotations[qIdx + 0] = s * (qx - qw);
      rotations[qIdx + 1] = s * (qy + qz);
      rotations[qIdx + 2] = s * (qz - qy);
      rotations[qIdx + 3] = s * (qw + qx);
    }
  }

  return {
    count: numPoints,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    shDegree,
    shRest,
    rawBytes: rawInput,
    fileName,
  };
}

/**
 * Encode GaussianSplatData into a gzipped SPZ v2 Uint8Array.
 * Useful for round-trip unit tests and exporting procedural splats for Spark.js!
 */
export async function encodeSpzV2(
  data: Omit<GaussianSplatData, 'rawBytes' | 'fileName'>,
  fractionalBits = 12,
  compress = true,
): Promise<Uint8Array> {
  const n = data.count;
  const shDim = shDimForDegree(data.shDegree);
  const bodySize =
    16 +
    n * 9 + // positions (3 x int24)
    n * 1 + // alpha
    n * 3 + // color
    n * 3 + // scales
    n * 3 + // rotations (v2 3-byte)
    n * shDim * 3;

  const raw = new Uint8Array(bodySize);
  const view = new DataView(raw.buffer);
  view.setUint32(0, SPZ_MAGIC, true);
  view.setUint32(4, 2, true); // version 2
  view.setUint32(8, n, true);
  raw[12] = data.shDegree;
  raw[13] = fractionalBits;
  raw[14] = 0;
  raw[15] = 0;

  let offset = 16;
  const fixedScale = 1 << fractionalBits;
  for (let i = 0; i < n * 3; i++) {
    writeInt24LE(raw, offset, data.positions[i] * fixedScale);
    offset += 3;
  }

  for (let i = 0; i < n; i++) {
    raw[offset++] = Math.min(255, Math.max(0, Math.round(data.opacities[i] * 255)));
  }

  for (let i = 0; i < n * 3; i++) {
    const sh0 = (data.colors[i] - 0.5) / SH_C0;
    const encoded = (sh0 * COLOR_SCALE + 0.5) * 255.0;
    raw[offset++] = Math.min(255, Math.max(0, Math.round(encoded)));
  }

  for (let i = 0; i < n * 3; i++) {
    const logScale = Math.log(Math.max(1e-6, data.scales[i]));
    const encoded = (logScale + 10.0) * 16.0;
    raw[offset++] = Math.min(255, Math.max(0, Math.round(encoded)));
  }

  for (let i = 0; i < n; i++) {
    let x = data.rotations[i * 4 + 0];
    let y = data.rotations[i * 4 + 1];
    let z = data.rotations[i * 4 + 2];
    let w = data.rotations[i * 4 + 3];
    const len = Math.hypot(x, y, z, w) || 1;
    x /= len;
    y /= len;
    z /= len;
    w /= len;
    if (w < 0) {
      x = -x;
      y = -y;
      z = -z;
    }
    raw[offset++] = Math.min(255, Math.max(0, Math.round((x + 1) * 127.5)));
    raw[offset++] = Math.min(255, Math.max(0, Math.round((y + 1) * 127.5)));
    raw[offset++] = Math.min(255, Math.max(0, Math.round((z + 1) * 127.5)));
  }

  if (shDim > 0 && data.shRest) {
    const total = n * shDim * 3;
    for (let i = 0; i < total; i++) {
      raw[offset++] = Math.min(255, Math.max(0, Math.round(data.shRest[i] * 128 + 128)));
    }
  }

  return compress ? gzipBytes(raw) : raw;
}

function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -Infinity : Infinity);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

export { sigmoid, invSigmoid };
