import * as THREE from 'three';
import type { GaussianSplatData } from '../types/dataset';
import { Z_UP_TO_Y_UP } from './cameraMath';

const SH_C0 = 0.28209479177387814;

interface PlyProperty {
  name: string;
  type: string;
  isList: boolean;
  countType?: string;
  itemType?: string;
}

interface PlyElement {
  name: string;
  count: number;
  properties: PlyProperty[];
}

function byteSizeForPlyType(type: string): number {
  switch (type) {
    case 'char':
    case 'int8':
    case 'uchar':
    case 'uint8':
      return 1;
    case 'short':
    case 'int16':
    case 'ushort':
    case 'uint16':
      return 2;
    case 'int':
    case 'int32':
    case 'uint':
    case 'uint32':
    case 'float':
    case 'float32':
      return 4;
    case 'double':
    case 'float64':
      return 8;
    default:
      throw new Error(`Unsupported PLY property type: ${type}`);
  }
}

function readPlyScalar(view: DataView, offset: number, type: string, littleEndian: boolean): number {
  switch (type) {
    case 'char':
    case 'int8':
      return view.getInt8(offset);
    case 'uchar':
    case 'uint8':
      return view.getUint8(offset);
    case 'short':
    case 'int16':
      return view.getInt16(offset, littleEndian);
    case 'ushort':
    case 'uint16':
      return view.getUint16(offset, littleEndian);
    case 'int':
    case 'int32':
      return view.getInt32(offset, littleEndian);
    case 'uint':
    case 'uint32':
      return view.getUint32(offset, littleEndian);
    case 'float':
    case 'float32':
      return view.getFloat32(offset, littleEndian);
    case 'double':
    case 'float64':
      return view.getFloat64(offset, littleEndian);
    default:
      throw new Error(`Unsupported PLY scalar type: ${type}`);
  }
}

interface ParsedPlyHeader {
  format: 'ascii' | 'binary_little_endian' | 'binary_big_endian';
  elements: PlyElement[];
  bodyOffset: number;
}

function parsePlyHeader(bytes: Uint8Array): ParsedPlyHeader {
  // Locate 'end_header' in the first 64KB
  const maxScan = Math.min(bytes.byteLength, 65536);
  const decoder = new TextDecoder('ascii');
  const headStr = decoder.decode(bytes.subarray(0, maxScan));
  const endIdx = headStr.indexOf('end_header');
  if (endIdx === -1) {
    throw new Error('Malformed PLY file: missing end_header');
  }
  let bodyOffset = endIdx + 'end_header'.length;
  if (bytes[bodyOffset] === 0x0d) bodyOffset++;
  if (bytes[bodyOffset] === 0x0a) bodyOffset++;

  const lines = headStr.slice(0, endIdx).split(/\r?\n/);
  let format: ParsedPlyHeader['format'] = 'binary_little_endian';
  const elements: PlyElement[] = [];
  let current: PlyElement | null = null;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('comment') || line === 'ply') continue;
    const parts = line.split(/\s+/);
    if (parts[0] === 'format' && parts.length >= 2) {
      if (parts[1] === 'ascii' || parts[1] === 'binary_little_endian' || parts[1] === 'binary_big_endian') {
        format = parts[1];
      }
    } else if (parts[0] === 'element' && parts.length >= 3) {
      current = { name: parts[1], count: parseInt(parts[2], 10), properties: [] };
      elements.push(current);
    } else if (parts[0] === 'property' && current) {
      if (parts[1] === 'list' && parts.length >= 5) {
        current.properties.push({
          name: parts[4],
          type: 'list',
          isList: true,
          countType: parts[2],
          itemType: parts[3],
        });
      } else if (parts.length >= 3) {
        current.properties.push({
          name: parts[2],
          type: parts[1],
          isList: false,
        });
      }
    }
  }

  return { format, elements, bodyOffset };
}

/**
 * Spark consumes raw PLY bytes, including all higher-order SH coefficients.
 * Bake GW's world-space mip filter into a separate copy and clear its radius
 * so another pass is a no-op. Ordinary PLYs pass through without copying.
 */
export function prepareSplatPly(bytes: Uint8Array, header = parsePlyHeader(bytes)): Uint8Array {
  const vertex = header.elements.find((el) => el.name === 'vertex');
  if (!vertex?.properties.some((p) => p.name === 'filter_3D')) return bytes;
  if (vertex !== header.elements[0] || vertex.properties.some((p) => p.isList)) {
    throw new Error('Expected a Gaussian Wrapping PLY with fixed-size vertices first');
  }
  const fields = ['scale_0', 'scale_1', 'scale_2', 'opacity', 'filter_3D'];
  const indices = fields.map((name) => vertex.properties.findIndex((p) => p.name === name));
  if (indices.includes(-1)) throw new Error('filter_3D requires log scales and opacity logits');
  const values = new Float64Array(5);
  const bake = () => {
    const radius = values[4];
    if (radius === 0) return;
    if (!Number.isFinite(radius) || radius < 0) throw new Error('Invalid filter_3D radius');
    const logR = Math.log(radius);
    const a = values[3];
    let logAlpha = Math.min(a, 0) - Math.log1p(Math.exp(-Math.abs(a)));
    for (let j = 0; j < 3; j++) {
      const s = values[j];
      values[j] = Math.max(s, logR) + 0.5 * Math.log1p(Math.exp(-2 * Math.abs(s - logR)));
      logAlpha += s - values[j];
    }
    values[3] = logAlpha - Math.log(Math.max(-Math.expm1(logAlpha), 1e-30));
    values[4] = 0;
  };
  if (header.format === 'ascii') {
    const lines = new TextDecoder().decode(bytes.subarray(header.bodyOffset)).split(/\r?\n/);
    for (let i = 0, row = 0; row < vertex.count; i++) {
      if (i >= lines.length) throw new Error('Truncated Gaussian PLY');
      if (!lines[i].trim()) continue;
      const columns = lines[i].trim().split(/\s+/);
      indices.forEach((idx, j) => { values[j] = Number(columns[idx]); });
      bake();
      indices.forEach((idx, j) => { columns[idx] = String(values[j]); });
      lines[i] = columns.join(' ');
      row++;
    }
    const body = new TextEncoder().encode(lines.join('\n'));
    const result = new Uint8Array(header.bodyOffset + body.length);
    result.set(bytes.subarray(0, header.bodyOffset));
    result.set(body, header.bodyOffset);
    return result;
  }
  let stride = 0;
  const offsets = vertex.properties.map((p) => {
    const offset = stride;
    stride += byteSizeForPlyType(p.type);
    return offset;
  });
  const fieldsToBake = indices.map((idx) => {
    const type = vertex.properties[idx].type;
    if (!['float', 'float32', 'double', 'float64'].includes(type)) {
      throw new Error('Expected floating-point GW parameters');
    }
    return { offset: offsets[idx], double: byteSizeForPlyType(type) === 8 };
  });
  const result = new Uint8Array(bytes);
  const view = new DataView(result.buffer, header.bodyOffset);
  const le = header.format === 'binary_little_endian';
  for (let i = 0; i < vertex.count; i++) {
    const base = i * stride;
    for (let j = 0; j < fieldsToBake.length; j++) {
      const { offset, double } = fieldsToBake[j];
      values[j] = double ? view.getFloat64(base + offset, le) : view.getFloat32(base + offset, le);
    }
    bake();
    for (let j = 0; j < fieldsToBake.length; j++) {
      const { offset, double } = fieldsToBake[j];
      if (double) view.setFloat64(base + offset, values[j], le);
      else view.setFloat32(base + offset, values[j], le);
    }
  }
  return result;
}

/**
 * Parse a 3D Gaussian Splat PLY file (standard INRIA / gsplat format) into GaussianSplatData.
 * Supports ascii, binary_little_endian, and binary_big_endian.
 */
export function parseSplatPly(
  buffer: ArrayBuffer | Uint8Array,
  fileName = 'scene_gaussians.ply',
  worldUp: 'y' | 'z' = 'y',
): GaussianSplatData {
  const source = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const header = parsePlyHeader(source);
  const bytes = prepareSplatPly(source, header);
  const vertexEl = header.elements.find((e) => e.name === 'vertex');
  if (!vertexEl) {
    throw new Error('PLY file does not contain a vertex element');
  }

  const count = vertexEl.count;
  const propMap = new Map<string, { idx: number; offset: number; type: string }>();
  let stride = 0;
  vertexEl.properties.forEach((p, idx) => {
    if (p.isList) {
      throw new Error('Gaussian PLY vertex element cannot contain list properties');
    }
    propMap.set(p.name, { idx, offset: stride, type: p.type });
    stride += byteSizeForPlyType(p.type);
  });

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const colors = new Float32Array(count * 3);

  const hasSH = propMap.has('f_dc_0');
  const hasRgb = propMap.has('red') && propMap.has('green') && propMap.has('blue');
  const hasScale = propMap.has('scale_0');
  const hasRot = propMap.has('rot_0');
  const hasOpacity = propMap.has('opacity');

  const rotFix = worldUp === 'z' ? new THREE.Quaternion().setFromRotationMatrix(Z_UP_TO_Y_UP) : null;
  const tmpQ = new THREE.Quaternion();

  if (header.format === 'ascii') {
    const bodyText = new TextDecoder('ascii').decode(bytes.subarray(header.bodyOffset));
    const lines = bodyText.split(/\r?\n/);
    let lineIdx = 0;
    for (let i = 0; i < count; i++) {
      while (lineIdx < lines.length && !lines[lineIdx].trim()) lineIdx++;
      const cols = (lines[lineIdx++] ?? '').trim().split(/\s+/).map(Number);

      const px = cols[propMap.get('x')?.idx ?? 0] ?? 0;
      const py = cols[propMap.get('y')?.idx ?? 1] ?? 0;
      const pz = cols[propMap.get('z')?.idx ?? 2] ?? 0;
      if (worldUp === 'z') {
        positions[i * 3 + 0] = px;
        positions[i * 3 + 1] = pz;
        positions[i * 3 + 2] = -py;
      } else {
        positions[i * 3 + 0] = px;
        positions[i * 3 + 1] = py;
        positions[i * 3 + 2] = pz;
      }

      if (hasScale) {
        scales[i * 3 + 0] = Math.exp(cols[propMap.get('scale_0')!.idx]);
        scales[i * 3 + 1] = Math.exp(cols[propMap.get('scale_1')!.idx]);
        scales[i * 3 + 2] = Math.exp(cols[propMap.get('scale_2')!.idx]);
      } else {
        scales[i * 3 + 0] = scales[i * 3 + 1] = scales[i * 3 + 2] = 0.012;
      }

      if (hasRot) {
        // Standard 3DGS PLY stores rot_0=w, rot_1=x, rot_2=y, rot_3=z
        const w = cols[propMap.get('rot_0')!.idx];
        const x = cols[propMap.get('rot_1')!.idx];
        const y = cols[propMap.get('rot_2')!.idx];
        const z = cols[propMap.get('rot_3')!.idx];
        tmpQ.set(x, y, z, w).normalize();
        if (rotFix) tmpQ.premultiply(rotFix);
        rotations[i * 4 + 0] = tmpQ.x;
        rotations[i * 4 + 1] = tmpQ.y;
        rotations[i * 4 + 2] = tmpQ.z;
        rotations[i * 4 + 3] = tmpQ.w;
      } else {
        rotations[i * 4 + 3] = 1;
      }

      opacities[i] = hasOpacity ? 1 / (1 + Math.exp(-cols[propMap.get('opacity')!.idx])) : 0.9;

      if (hasSH) {
        colors[i * 3 + 0] = Math.min(1, Math.max(0, 0.5 + SH_C0 * cols[propMap.get('f_dc_0')!.idx]));
        colors[i * 3 + 1] = Math.min(1, Math.max(0, 0.5 + SH_C0 * cols[propMap.get('f_dc_1')!.idx]));
        colors[i * 3 + 2] = Math.min(1, Math.max(0, 0.5 + SH_C0 * cols[propMap.get('f_dc_2')!.idx]));
      } else if (hasRgb) {
        colors[i * 3 + 0] = (cols[propMap.get('red')!.idx] ?? 180) / 255;
        colors[i * 3 + 1] = (cols[propMap.get('green')!.idx] ?? 180) / 255;
        colors[i * 3 + 2] = (cols[propMap.get('blue')!.idx] ?? 180) / 255;
      } else {
        colors[i * 3 + 0] = colors[i * 3 + 1] = colors[i * 3 + 2] = 0.72;
      }
    }
  } else {
    const le = header.format === 'binary_little_endian';
    const view = new DataView(bytes.buffer, bytes.byteOffset + header.bodyOffset);
    const pX = propMap.get('x')!;
    const pY = propMap.get('y')!;
    const pZ = propMap.get('z')!;
    const pS0 = propMap.get('scale_0');
    const pS1 = propMap.get('scale_1');
    const pS2 = propMap.get('scale_2');
    const pR0 = propMap.get('rot_0');
    const pR1 = propMap.get('rot_1');
    const pR2 = propMap.get('rot_2');
    const pR3 = propMap.get('rot_3');
    const pOp = propMap.get('opacity');
    const pC0 = propMap.get('f_dc_0');
    const pC1 = propMap.get('f_dc_1');
    const pC2 = propMap.get('f_dc_2');
    const pRed = propMap.get('red');
    const pGrn = propMap.get('green');
    const pBlu = propMap.get('blue');

    for (let i = 0; i < count; i++) {
      const base = i * stride;
      const px = readPlyScalar(view, base + pX.offset, pX.type, le);
      const py = readPlyScalar(view, base + pY.offset, pY.type, le);
      const pz = readPlyScalar(view, base + pZ.offset, pZ.type, le);

      if (worldUp === 'z') {
        positions[i * 3 + 0] = px;
        positions[i * 3 + 1] = pz;
        positions[i * 3 + 2] = -py;
      } else {
        positions[i * 3 + 0] = px;
        positions[i * 3 + 1] = py;
        positions[i * 3 + 2] = pz;
      }

      if (pS0 && pS1 && pS2) {
        scales[i * 3 + 0] = Math.exp(readPlyScalar(view, base + pS0.offset, pS0.type, le));
        scales[i * 3 + 1] = Math.exp(readPlyScalar(view, base + pS1.offset, pS1.type, le));
        scales[i * 3 + 2] = Math.exp(readPlyScalar(view, base + pS2.offset, pS2.type, le));
      } else {
        scales[i * 3 + 0] = scales[i * 3 + 1] = scales[i * 3 + 2] = 0.012;
      }

      if (pR0 && pR1 && pR2 && pR3) {
        const w = readPlyScalar(view, base + pR0.offset, pR0.type, le);
        const x = readPlyScalar(view, base + pR1.offset, pR1.type, le);
        const y = readPlyScalar(view, base + pR2.offset, pR2.type, le);
        const z = readPlyScalar(view, base + pR3.offset, pR3.type, le);
        tmpQ.set(x, y, z, w).normalize();
        if (rotFix) tmpQ.premultiply(rotFix);
        rotations[i * 4 + 0] = tmpQ.x;
        rotations[i * 4 + 1] = tmpQ.y;
        rotations[i * 4 + 2] = tmpQ.z;
        rotations[i * 4 + 3] = tmpQ.w;
      } else {
        rotations[i * 4 + 3] = 1;
      }

      opacities[i] = pOp ? 1 / (1 + Math.exp(-readPlyScalar(view, base + pOp.offset, pOp.type, le))) : 0.9;

      if (pC0 && pC1 && pC2) {
        colors[i * 3 + 0] = Math.min(1, Math.max(0, 0.5 + SH_C0 * readPlyScalar(view, base + pC0.offset, pC0.type, le)));
        colors[i * 3 + 1] = Math.min(1, Math.max(0, 0.5 + SH_C0 * readPlyScalar(view, base + pC1.offset, pC1.type, le)));
        colors[i * 3 + 2] = Math.min(1, Math.max(0, 0.5 + SH_C0 * readPlyScalar(view, base + pC2.offset, pC2.type, le)));
      } else if (pRed && pGrn && pBlu) {
        const div = pRed.type.includes('float') ? 1 : 255;
        colors[i * 3 + 0] = readPlyScalar(view, base + pRed.offset, pRed.type, le) / div;
        colors[i * 3 + 1] = readPlyScalar(view, base + pGrn.offset, pGrn.type, le) / div;
        colors[i * 3 + 2] = readPlyScalar(view, base + pBlu.offset, pBlu.type, le) / div;
      } else {
        colors[i * 3 + 0] = colors[i * 3 + 1] = colors[i * 3 + 2] = 0.72;
      }
    }
  }

  return {
    count,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    shDegree: 0,
    rawBytes: bytes,
    fileName,
  };
}
