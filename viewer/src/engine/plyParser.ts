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
 * Parse a 3D Gaussian Splat PLY file (standard INRIA / gsplat format) into GaussianSplatData.
 * Supports ascii, binary_little_endian, and binary_big_endian.
 */
export function parseSplatPly(
  buffer: ArrayBuffer | Uint8Array,
  fileName = 'scene_gaussians.ply',
  worldUp: 'y' | 'z' = 'y',
): GaussianSplatData {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const header = parsePlyHeader(bytes);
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
