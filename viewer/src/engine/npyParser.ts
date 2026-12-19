/**
 * Pure TypeScript NumPy (.npy) and ZIP archive (.npz) parser.
 * Supports reading Human2Sim legacy `result.npz` and `contacts.npz` directly in the browser
 * without external binary dependencies.
 */

export interface NpyArray {
  dtype: string;
  shape: number[];
  fortranOrder: boolean;
  data: Float32Array | Float64Array | Int32Array | Uint32Array | Uint8Array | Int16Array;
}

const NPY_MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]; // \x93NUMPY

export function parseNpy(buffer: ArrayBuffer | Uint8Array): NpyArray {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  for (let i = 0; i < NPY_MAGIC.length; i++) {
    if (bytes[i] !== NPY_MAGIC[i]) {
      throw new Error('Invalid NPY magic header');
    }
  }
  const major = bytes[6];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let headerLen: number;
  let headerStart: number;
  if (major === 1) {
    headerLen = view.getUint16(8, true);
    headerStart = 10;
  } else {
    headerLen = view.getUint32(8, true);
    headerStart = 12;
  }

  const headerText = new TextDecoder('ascii').decode(
    bytes.subarray(headerStart, headerStart + headerLen),
  );
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  const fortranMatch = headerText.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]*)\)/);

  if (!descrMatch || !shapeMatch) {
    throw new Error(`Malformed NPY header: ${headerText}`);
  }

  const dtype = descrMatch[1];
  const fortranOrder = fortranMatch?.[1] === 'True';
  const shape = shapeMatch[1]
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => parseInt(s, 10));

  const count = shape.reduce((acc, d) => acc * d, 1);
  const dataOffset = headerStart + headerLen;
  const rawSlice = bytes.slice(dataOffset);
  const dv = new DataView(rawSlice.buffer);
  const littleEndian = !dtype.startsWith('>');

  if (dtype.endsWith('f4')) {
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('f8')) {
    const out = new Float64Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat64(i * 8, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('i4')) {
    const out = new Int32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getInt32(i * 4, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('u4')) {
    const out = new Uint32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getUint32(i * 4, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('i2')) {
    const out = new Int16Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getInt16(i * 2, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('b1') || dtype.endsWith('u1') || dtype.endsWith('i1')) {
    const out = new Uint8Array(count);
    for (let i = 0; i < count; i++) out[i] = rawSlice[i];
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('i8')) {
    // Downcast int64 to Float64/Int32 safely for frame indices
    const out = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = Number(dv.getBigInt64(i * 8, littleEndian));
    }
    return { dtype, shape, fortranOrder, data: out };
  }

  throw new Error(`Unsupported NPY dtype: ${dtype}`);
}

/**
 * Serialize a Float32Array or Uint8Array to a valid NPY v1.0 Uint8Array (used by tests).
 */
export function encodeNpy(
  data: Float32Array | Uint8Array | Int32Array,
  shape: number[],
): Uint8Array {
  const descr =
    data instanceof Float32Array ? '<f4' : data instanceof Int32Array ? '<i4' : '|b1';
  const shapeStr = shape.length === 1 ? `${shape[0]},` : shape.join(', ');
  let header = `{'descr': '${descr}', 'fortran_order': False, 'shape': (${shapeStr}), }`;
  const padLen = 16 - ((10 + header.length + 1) % 16);
  header = header + ' '.repeat(padLen % 16) + '\n';
  const headerBytes = new TextEncoder().encode(header);
  const payload = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const out = new Uint8Array(10 + headerBytes.length + payload.length);
  out.set(NPY_MAGIC, 0);
  out[6] = 1;
  out[7] = 0;
  new DataView(out.buffer).setUint16(8, headerBytes.length, true);
  out.set(headerBytes, 10);
  out.set(payload, 10 + headerBytes.length);
  return out;
}

async function inflateRaw(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream !== 'undefined') {
    const copy = new Uint8Array(compressed.byteLength);
    copy.set(compressed);
    const stream = new Blob([copy]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    const ab = await new Response(stream).arrayBuffer();
    return new Uint8Array(ab);
  }
  const dynamicImport = new Function('m', 'return import(m)') as (m: string) => Promise<{
    inflateRawSync: (buf: Uint8Array) => Uint8Array;
  }>;
  const zlib = await dynamicImport('node:zlib');
  return new Uint8Array(zlib.inflateRawSync(compressed));
}

/**
 * Parse a `.npz` (ZIP of `.npy` files) buffer into a map of key -> NpyArray.
 * Reads ZIP Central Directory so data descriptors / streaming ZIPs written by Python `np.savez` work reliably.
 */
export async function parseNpz(buffer: ArrayBuffer | Uint8Array): Promise<Record<string, NpyArray>> {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  // Locate End of Central Directory (EOCD) signature 0x06054b50
  let eocdOffset = -1;
  const minOffset = Math.max(0, bytes.byteLength - 65557);
  for (let i = bytes.byteLength - 22; i >= minOffset; i--) {
    if (view.getUint32(i, true) === 0x06054b50) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset === -1) {
    throw new Error('Invalid NPZ/ZIP file: EOCD signature not found');
  }

  const entryCount = view.getUint16(eocdOffset + 10, true);
  const cdOffset = view.getUint32(eocdOffset + 16, true);
  const result: Record<string, NpyArray> = {};
  const decoder = new TextDecoder('utf-8');

  let pos = cdOffset;
  for (let i = 0; i < entryCount; i++) {
    if (view.getUint32(pos, true) !== 0x02014b50) {
      throw new Error(`Invalid ZIP central directory entry at offset ${pos}`);
    }
    const method = view.getUint16(pos + 10, true);
    const compSize = view.getUint32(pos + 20, true);
    const nameLen = view.getUint16(pos + 28, true);
    const extraLen = view.getUint16(pos + 30, true);
    const commentLen = view.getUint16(pos + 32, true);
    const localHeaderOffset = view.getUint32(pos + 42, true);
    const name = decoder.decode(bytes.subarray(pos + 46, pos + 46 + nameLen));
    pos += 46 + nameLen + extraLen + commentLen;

    if (!name.endsWith('.npy')) continue;

    // Read local file header to find payload start
    const localNameLen = view.getUint16(localHeaderOffset + 26, true);
    const localExtraLen = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + localNameLen + localExtraLen;
    const rawEntry = bytes.subarray(dataStart, dataStart + compSize);

    let uncompressed: Uint8Array;
    if (method === 0) {
      uncompressed = rawEntry;
    } else if (method === 8) {
      uncompressed = await inflateRaw(rawEntry);
    } else {
      throw new Error(`Unsupported ZIP compression method ${method} for ${name}`);
    }

    const key = name.slice(0, -4);
    result[key] = parseNpy(uncompressed);
  }

  return result;
}

/**
 * Create a minimal uncompressed ZIP (.npz) archive from named .npy buffers (for unit tests).
 */
export function buildUncompressedNpz(entries: Record<string, Uint8Array>): Uint8Array {
  const encoder = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const cdParts: Uint8Array[] = [];
  let offset = 0;

  const keys = Object.keys(entries);
  for (const key of keys) {
    const fileName = key.endsWith('.npy') ? key : `${key}.npy`;
    const nameBytes = encoder.encode(fileName);
    const data = entries[key];

    const local = new Uint8Array(30 + nameBytes.length + data.length);
    const ldv = new DataView(local.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(8, 0, true); // stored
    ldv.setUint32(18, data.length, true);
    ldv.setUint32(22, data.length, true);
    ldv.setUint16(26, nameBytes.length, true);
    local.set(nameBytes, 30);
    local.set(data, 30 + nameBytes.length);
    localParts.push(local);

    const cd = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(cd.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint32(20, data.length, true);
    cdv.setUint32(24, data.length, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint32(42, offset, true);
    cd.set(nameBytes, 46);
    cdParts.push(cd);

    offset += local.length;
  }

  const cdStart = offset;
  let cdSize = 0;
  for (const p of cdParts) cdSize += p.length;

  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(8, keys.length, true);
  edv.setUint16(10, keys.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, cdStart, true);

  const total = new Uint8Array(cdStart + cdSize + 22);
  let cursor = 0;
  for (const p of localParts) {
    total.set(p, cursor);
    cursor += p.length;
  }
  for (const p of cdParts) {
    total.set(p, cursor);
    cursor += p.length;
  }
  total.set(eocd, cursor);
  return total;
}
