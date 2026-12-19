import * as THREE from 'three';
import { parquetReadObjects } from 'hyparquet';
import {
  TRACKING_STATUS,
  TRACKING_STATUS_NAMES,
  type CameraIntrinsics,
  type ContactBufferData,
  type DatasetV2Manifest,
  type EnvLightingConfig,
  type GaussianSplatData,
  type LoadedSceneDataset,
  type QualityMetricsSummary,
  type RolloutTrajectory,
  type TrajectoryBuffers,
  type TrackingStatusCode,
} from '../types/dataset';
import {
  opencvCamToWorldToThreeMatrix,
  projectWorldPointToPixel,
  rigidRowMajorToThreeMatrix,
} from './cameraMath';
import { loadLegacyBundle, type VirtualFileMap } from './LegacyBundleAdapter';
import { parseSplatPly, prepareSplatPly } from './plyParser';
import { buildArticulatedHandJoints, buildProceduralSampleScene } from './ProceduralSampleScene';
import { parseSpz } from './spzParser';

const STATUS_NAME_TO_CODE = new Map<string, TrackingStatusCode>(
  TRACKING_STATUS_NAMES.map((name, idx) => [name, idx as TrackingStatusCode]),
);

function parseStatusValue(v: unknown): TrackingStatusCode {
  if (typeof v === 'number' && v >= 0 && v <= 5) return v as TrackingStatusCode;
  if (typeof v === 'string') {
    return STATUS_NAME_TO_CODE.get(v.toUpperCase()) ?? TRACKING_STATUS.OBSERVED;
  }
  return TRACKING_STATUS.OBSERVED;
}

function normalizePath(p: string): string {
  return p.replace(/\\/g, '/').replace(/^\.\//, '').replace(/^\//, '').toLowerCase();
}

function createUrlFileMap(baseUrl: string): VirtualFileMap {
  const cleanBase = baseUrl.endsWith('/') ? baseUrl.slice(0, -1) : baseUrl;
  return {
    async getBytes(rel: string) {
      try {
        const res = await fetch(`${cleanBase}/${rel.replace(/^\//, '')}`);
        if (!res.ok) return null;
        return new Uint8Array(await res.arrayBuffer());
      } catch {
        return null;
      }
    },
    async getText(rel: string) {
      try {
        const res = await fetch(`${cleanBase}/${rel.replace(/^\//, '')}`);
        if (!res.ok) return null;
        return await res.text();
      } catch {
        return null;
      }
    },
    async createBlobUrl(rel: string) {
      try {
        const url = `${cleanBase}/${rel.replace(/^\//, '')}`;
        const res = await fetch(url, { method: 'HEAD' });
        if (!res.ok) return null;
        return url;
      } catch {
        return null;
      }
    },
    listPaths() {
      return [];
    },
  };
}

export function createFileListMap(fileEntries: Array<{ path: string; file: File }>): VirtualFileMap {
  const map = new Map<string, File>();
  // Strip common top-level directory prefix if all files share one
  const splitPaths = fileEntries.map((e) => normalizePath(e.path).split('/'));
  const hasCommonRoot =
    splitPaths.length > 0 &&
    splitPaths[0].length > 1 &&
    splitPaths.every((parts) => parts[0] === splitPaths[0][0]);

  for (let i = 0; i < fileEntries.length; i++) {
    const parts = hasCommonRoot ? splitPaths[i].slice(1) : splitPaths[i];
    const rel = parts.join('/');
    if (rel) map.set(rel, fileEntries[i].file);
  }

  return {
    async getBytes(rel: string) {
      const f = map.get(normalizePath(rel));
      if (!f) return null;
      return new Uint8Array(await f.arrayBuffer());
    },
    async getText(rel: string) {
      const f = map.get(normalizePath(rel));
      if (!f) return null;
      return await f.text();
    },
    async createBlobUrl(rel: string, mime?: string) {
      const f = map.get(normalizePath(rel));
      if (!f) return null;
      const blob = mime ? new Blob([await f.arrayBuffer()], { type: mime }) : f;
      return URL.createObjectURL(blob);
    },
    listPaths() {
      return Array.from(map.keys());
    },
  };
}

async function readParquetRows(bytes: Uint8Array): Promise<Record<string, unknown>[]> {
  const ab = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(ab).set(bytes);
  const rows = await parquetReadObjects({ file: ab });
  return rows as Record<string, unknown>[];
}

function extractMatrix16(row: Record<string, unknown>, prefix: string): Float32Array | null {
  const direct = row[prefix];
  if (Array.isArray(direct) && direct.length === 16) {
    return Float32Array.from(direct.map(Number));
  }
  if (direct instanceof Float32Array && direct.length === 16) {
    return direct;
  }
  if (row[`${prefix}_00`] !== undefined) {
    const out = new Float32Array(16);
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        out[r * 4 + c] = Number(row[`${prefix}_${r}${c}`] ?? (r === c ? 1 : 0));
      }
    }
    return out;
  }
  if (row[`${prefix}_tx`] !== undefined || row[`${prefix}_x`] !== undefined) {
    const tx = Number(row[`${prefix}_tx`] ?? row[`${prefix}_x`] ?? 0);
    const ty = Number(row[`${prefix}_ty`] ?? row[`${prefix}_y`] ?? 0);
    const tz = Number(row[`${prefix}_tz`] ?? row[`${prefix}_z`] ?? 0);
    const qx = Number(row[`${prefix}_qx`] ?? 0);
    const qy = Number(row[`${prefix}_qy`] ?? 0);
    const qz = Number(row[`${prefix}_qz`] ?? 0);
    const qw = Number(row[`${prefix}_qw`] ?? 1);
    const m = new THREE.Matrix4().compose(
      new THREE.Vector3(tx, ty, tz),
      new THREE.Quaternion(qx, qy, qz, qw).normalize(),
      new THREE.Vector3(1, 1, 1),
    );
    // Return row-major 16 for consistent conversion
    const e = m.elements;
    return new Float32Array([
      e[0], e[4], e[8], e[12],
      e[1], e[5], e[9], e[13],
      e[2], e[6], e[10], e[14],
      e[3], e[7], e[11], e[15],
    ]);
  }
  return null;
}

async function readTableRows(
  files: VirtualFileMap,
  path?: string | null,
): Promise<Record<string, unknown>[] | null> {
  if (!path) return null;
  if (path.toLowerCase().endsWith('.json')) {
    const txt = await files.getText(path);
    if (!txt) return null;
    const parsed = JSON.parse(txt) as unknown;
    if (Array.isArray(parsed)) {
      return parsed as Record<string, unknown>[];
    }
    if (parsed && typeof parsed === 'object') {
      const cols = parsed as Record<string, unknown>;
      const keys = Object.keys(cols).filter((k) => Array.isArray(cols[k]));
      if (keys.length === 0) return [];
      const rowCount = (cols[keys[0]] as unknown[]).length;
      const rows: Record<string, unknown>[] = new Array(rowCount);
      for (let i = 0; i < rowCount; i++) {
        const r: Record<string, unknown> = {};
        for (const k of keys) {
          r[k] = (cols[k] as unknown[])[i];
        }
        rows[i] = r;
      }
      return rows;
    }
    return null;
  }
  const bytes = await files.getBytes(path);
  if (!bytes) return null;
  return readParquetRows(bytes);
}

function poseRowToRowMajor16(
  row: Record<string, unknown>,
  prefix = '',
): Float32Array | null {
  const p = prefix ? `${prefix}_` : '';
  if (row[`${p}tx`] === undefined && row[`${p}x`] === undefined) {
    return null;
  }
  const tx = Number(row[`${p}tx`] ?? row[`${p}x`] ?? 0);
  const ty = Number(row[`${p}ty`] ?? row[`${p}y`] ?? 0);
  const tz = Number(row[`${p}tz`] ?? row[`${p}z`] ?? 0);
  const qx = Number(row[`${p}qx`] ?? 0);
  const qy = Number(row[`${p}qy`] ?? 0);
  const qz = Number(row[`${p}qz`] ?? 0);
  const qw = Number(row[`${p}qw`] ?? 1);
  const m = new THREE.Matrix4().compose(
    new THREE.Vector3(tx, ty, tz),
    new THREE.Quaternion(qx, qy, qz, qw).normalize(),
    new THREE.Vector3(1, 1, 1),
  );
  const e = m.elements;
  return new Float32Array([
    e[0], e[4], e[8], e[12],
    e[1], e[5], e[9], e[13],
    e[2], e[6], e[10], e[14],
    e[3], e[7], e[11], e[15],
  ]);
}

function normalizeEnvLighting(
  raw: Record<string, unknown>,
  base: EnvLightingConfig,
  worldUp: 'y' | 'z',
): EnvLightingConfig {
  const out: EnvLightingConfig = {
    dominantLight: { ...base.dominantLight },
    ambient: { ...base.ambient },
    exposure: base.exposure,
    iblPreset: base.iblPreset,
  };
  if (raw.dominantLight && typeof raw.dominantLight === 'object') {
    Object.assign(out.dominantLight, raw.dominantLight);
  }
  if (raw.ambient && typeof raw.ambient === 'object') {
    Object.assign(out.ambient, raw.ambient);
  }
  if (typeof raw.exposure === 'number') out.exposure = raw.exposure;
  if (typeof raw.iblPreset === 'string') {
    out.iblPreset = raw.iblPreset as EnvLightingConfig['iblPreset'];
  }
  // Support Python v2d_dataset snake_case env_lighting.json
  if (Array.isArray(raw.dominant_light_dir) && raw.dominant_light_dir.length === 3) {
    const [dx, dy, dz] = raw.dominant_light_dir.map(Number);
    out.dominantLight.direction = worldUp === 'z' ? [dx * 2.8, dz * 2.8, -dy * 2.8] : [dx * 2.8, dy * 2.8, dz * 2.8];
  }
  if (Array.isArray(raw.dominant_light_color) && raw.dominant_light_color.length === 3) {
    out.dominantLight.color = raw.dominant_light_color.map(Number) as [number, number, number];
  }
  if (typeof raw.dominant_light_intensity === 'number') {
    out.dominantLight.intensity = raw.dominant_light_intensity;
  }
  if (Array.isArray(raw.ambient_color) && raw.ambient_color.length === 3) {
    const [r, g, b] = raw.ambient_color.map(Number);
    out.ambient.skyColor = [r, g, b];
    out.ambient.groundColor = [r * 0.4, g * 0.38, b * 0.35];
  }
  return out;
}

async function parseSplatAsset(
  bytes: Uint8Array,
  fileName: string,
  worldUp: 'y' | 'z',
): Promise<GaussianSplatData> {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.spz')) {
    return parseSpz(bytes, fileName, worldUp);
  }
  if (lower.endsWith('.ply')) {
    return parseSplatPly(bytes, fileName, worldUp);
  }
  // For .rad or unknown Spark-native binary formats, preserve rawBytes so Spark SplatMesh can load directly
  return {
    count: 0,
    positions: new Float32Array(0),
    scales: new Float32Array(0),
    rotations: new Float32Array(0),
    opacities: new Float32Array(0),
    colors: new Float32Array(0),
    shDegree: 0,
    rawBytes: bytes,
    fileName,
  };
}

/**
 * Load a Scene Dataset v2 (`dataset.json` + Parquet/JSON tracks + SPZ/PLY + GLB + env_lighting.json + video)
 * from a VirtualFileMap. Supports both canonical Python `v2d_dataset` manifests and legacy-v2 `assets.*` manifests.
 */
export async function loadDatasetV2FromFileMap(
  files: VirtualFileMap,
  fallbackName = 'Human2Sim Dataset v2',
): Promise<LoadedSceneDataset> {
  const jsonText = await files.getText('dataset.json');
  if (!jsonText) {
    throw new Error('Missing dataset.json');
  }
  const manifest = JSON.parse(jsonText) as DatasetV2Manifest;
  const numFrames = Math.max(1, manifest.num_frames || 1);
  const fps = manifest.fps || 30;
  const worldUp: 'y' | 'z' =
    manifest.world_up === 'z' || manifest.world_up === 'z_up' ? 'z' : 'y';

  const rawCam = manifest.camera as
    | ({ intrinsics?: CameraIntrinsics; coord_convention?: 'opencv' | 'opengl' } & Partial<CameraIntrinsics>)
    | undefined;
  const intrinsics: CameraIntrinsics =
    rawCam?.intrinsics ??
    (rawCam && typeof rawCam.fx === 'number'
      ? {
          fx: rawCam.fx,
          fy: rawCam.fy ?? rawCam.fx,
          cx: rawCam.cx ?? (rawCam.width ?? 640) * 0.5,
          cy: rawCam.cy ?? (rawCam.height ?? 480) * 0.5,
          width: rawCam.width ?? 640,
          height: rawCam.height ?? 480,
          near: rawCam.near ?? 0.02,
          far: rawCam.far ?? 80,
        }
      : {
          fx: 720,
          fy: 720,
          cx: 640,
          cy: 360,
          width: 1280,
          height: 720,
          near: 0.02,
          far: 80,
        });

  let lighting: EnvLightingConfig = {
    dominantLight: {
      direction: [1.6, 2.8, 1.4],
      color: [1.0, 0.97, 0.92],
      intensity: 2.7,
      castShadow: true,
    },
    ambient: {
      skyColor: [0.68, 0.76, 0.92],
      groundColor: [0.22, 0.18, 0.15],
      intensity: 0.72,
    },
    exposure: 1.05,
    iblPreset: 'studio',
  };

  const envLightingPath = manifest.static_scene?.env_lighting ?? manifest.assets?.env_lighting;
  if (envLightingPath) {
    const lightTxt = await files.getText(envLightingPath);
    if (lightTxt) {
      try {
        lighting = normalizeEnvLighting(
          JSON.parse(lightTxt) as Record<string, unknown>,
          lighting,
          worldUp,
        );
      } catch {
        // Keep studio defaults
      }
    }
  }

  const cameraMatrices = new Float32Array(numFrames * 16);
  const cameraValid = new Uint8Array(numFrames);
  const objectMatrices = new Float32Array(numFrames * 16);
  const objectStatus = new Uint8Array(numFrames);
  const reprojectionErrorPx = new Float32Array(numFrames);
  const projectedObject2D = new Float32Array(numFrames * 3);

  const leftHandWristMatrices = new Float32Array(numFrames * 16);
  const leftHandValid = new Uint8Array(numFrames);
  const leftHandJoints = new Float32Array(numFrames * 21 * 3);
  const rightHandWristMatrices = new Float32Array(numFrames * 16);
  const rightHandValid = new Uint8Array(numFrames);
  const rightHandJoints = new Float32Array(numFrames * 21 * 3);

  const tmpMat = new THREE.Matrix4();
  const isOpenCvCam = rawCam?.coord_convention !== 'opengl';

  // Initialize identity defaults so missing individual tracks never yield zero matrices
  tmpMat.identity();
  for (let f = 0; f < numFrames; f++) {
    cameraMatrices.set(tmpMat.elements, f * 16);
    objectMatrices.set(tmpMat.elements, f * 16);
    cameraValid[f] = 1;
    reprojectionErrorPx[f] = NaN;
    projectedObject2D[f * 3 + 0] = 0.5;
    projectedObject2D[f * 3 + 1] = 0.5;
    projectedObject2D[f * 3 + 2] = 0.08;
  }

  const tracksSpec = manifest.tracks;
  if (tracksSpec && (tracksSpec.camera || Object.keys(tracksSpec).some((k) => k.startsWith('object_')))) {
    // Canonical Python v2d_dataset split tracks layout (JSON or Parquet)
    const camRows = await readTableRows(files, tracksSpec.camera);
    if (camRows) {
      for (let i = 0; i < Math.min(camRows.length, numFrames); i++) {
        const row = camRows[i];
        const f = typeof row.frame_index === 'number' ? Math.min(numFrames - 1, Math.max(0, row.frame_index)) : i;
        const camRaw = poseRowToRowMajor16(row) ?? extractMatrix16(row, 'cam_to_world');
        if (camRaw) {
          if (isOpenCvCam) {
            opencvCamToWorldToThreeMatrix(camRaw, worldUp, tmpMat);
          } else {
            rigidRowMajorToThreeMatrix(camRaw, worldUp, tmpMat);
          }
          cameraMatrices.set(tmpMat.elements, f * 16);
          cameraValid[f] = row.valid === false ? 0 : 1;
        }
      }
    }

    const primaryObjId = manifest.objects?.[0]?.object_id;
    const objTrackKey =
      (primaryObjId && tracksSpec[`object_${primaryObjId}`] ? `object_${primaryObjId}` : undefined) ??
      Object.keys(tracksSpec).find((k) => k.startsWith('object_'));
    const objRows = await readTableRows(files, objTrackKey ? tracksSpec[objTrackKey] : undefined);
    if (objRows) {
      for (let i = 0; i < Math.min(objRows.length, numFrames); i++) {
        const row = objRows[i];
        const f = typeof row.frame_index === 'number' ? Math.min(numFrames - 1, Math.max(0, row.frame_index)) : i;
        const objRaw = poseRowToRowMajor16(row) ?? extractMatrix16(row, 'obj_to_world');
        if (objRaw) {
          rigidRowMajorToThreeMatrix(objRaw, worldUp, tmpMat);
          objectMatrices.set(tmpMat.elements, f * 16);
        }
        const statusCode = parseStatusValue(row.status_enum ?? row.tracking_status ?? row.status);
        objectStatus[f] = statusCode;
        reprojectionErrorPx[f] = Number(row.reprojection_error_px ?? row.reproj_err_px ?? NaN);
      }
    }

    const loadHandTrack = async (
      side: 'left' | 'right',
      path: string | null | undefined,
      wristBuf: Float32Array,
      validBuf: Uint8Array,
      jointsBuf: Float32Array,
    ) => {
      const hRows = await readTableRows(files, path);
      if (!hRows) return;
      for (let i = 0; i < Math.min(hRows.length, numFrames); i++) {
        const row = hRows[i];
        const f = typeof row.frame_index === 'number' ? Math.min(numFrames - 1, Math.max(0, row.frame_index)) : i;
        if (row.valid === false) continue;
        const hRaw = poseRowToRowMajor16(row);
        if (!hRaw) continue;
        rigidRowMajorToThreeMatrix(hRaw, worldUp, tmpMat);
        wristBuf.set(tmpMat.elements, f * 16);
        validBuf[f] = 1;
        let grasp = 0.35;
        if (Array.isArray(row.finger_pose) && row.finger_pose.length > 0) {
          let sumAbs = 0;
          for (const v of row.finger_pose) sumAbs += Math.abs(Number(v) || 0);
          const meanAbs = sumAbs / row.finger_pose.length;
          grasp = Math.min(1, Math.max(0, meanAbs * 4.5));
        }
        buildArticulatedHandJoints(tmpMat, side, grasp, jointsBuf, f * 63);
      }
    };

    await loadHandTrack('left', tracksSpec.hand_left, leftHandWristMatrices, leftHandValid, leftHandJoints);
    await loadHandTrack('right', tracksSpec.hand_right, rightHandWristMatrices, rightHandValid, rightHandJoints);

    // Project object centroid into normalized image space for Compare 2D overlay
    const camM = new THREE.Matrix4();
    const objM = new THREE.Matrix4();
    const objPos = new THREE.Vector3();
    for (let f = 0; f < numFrames; f++) {
      camM.fromArray(cameraMatrices, f * 16);
      objM.fromArray(objectMatrices, f * 16);
      objPos.setFromMatrixPosition(objM);
      const proj = projectWorldPointToPixel(objPos, camM, intrinsics);
      if (proj.inFront && Number.isFinite(proj.u) && Number.isFinite(proj.v)) {
        projectedObject2D[f * 3 + 0] = Math.min(1, Math.max(0, proj.u / intrinsics.width));
        projectedObject2D[f * 3 + 1] = Math.min(1, Math.max(0, proj.v / intrinsics.height));
        projectedObject2D[f * 3 + 2] = Math.min(0.22, Math.max(0.03, (0.075 * intrinsics.fx) / (Math.max(0.2, proj.depth) * intrinsics.width)));
      }
    }
  } else {
    // Legacy-v2 combined `trajectories.parquet`
    const trajPath = manifest.assets?.trajectories ?? 'trajectories.parquet';
    const trajRows = await readTableRows(files, trajPath);
    if (trajRows) {
      for (let i = 0; i < Math.min(trajRows.length, numFrames); i++) {
        const row = trajRows[i];
        const f = typeof row.frame === 'number' ? Math.min(numFrames - 1, Math.max(0, row.frame)) : i;

        const camRaw = extractMatrix16(row, 'cam_to_world') ?? extractMatrix16(row, 'camera');
        if (camRaw) {
          if (isOpenCvCam) {
            opencvCamToWorldToThreeMatrix(camRaw, worldUp, tmpMat);
          } else {
            rigidRowMajorToThreeMatrix(camRaw, worldUp, tmpMat);
          }
          cameraMatrices.set(tmpMat.elements, f * 16);
          cameraValid[f] = row.camera_valid === false ? 0 : 1;
        }

        const objRaw = extractMatrix16(row, 'obj_to_world') ?? extractMatrix16(row, 'object');
        if (objRaw) {
          rigidRowMajorToThreeMatrix(objRaw, worldUp, tmpMat);
          objectMatrices.set(tmpMat.elements, f * 16);
        }

        objectStatus[f] = parseStatusValue(row.tracking_status ?? row.status);
        reprojectionErrorPx[f] = Number(row.reprojection_error_px ?? row.reproj_err_px ?? NaN);

        const lw = extractMatrix16(row, 'left_hand_wrist') ?? extractMatrix16(row, 'left_wrist');
        if (lw && row.left_hand_valid !== false) {
          rigidRowMajorToThreeMatrix(lw, worldUp, tmpMat);
          leftHandWristMatrices.set(tmpMat.elements, f * 16);
          leftHandValid[f] = 1;
          buildArticulatedHandJoints(tmpMat, 'left', Number(row.left_grasp ?? 0.3), leftHandJoints, f * 63);
        }
        const rw = extractMatrix16(row, 'right_hand_wrist') ?? extractMatrix16(row, 'right_wrist');
        if (rw && row.right_hand_valid !== false) {
          rigidRowMajorToThreeMatrix(rw, worldUp, tmpMat);
          rightHandWristMatrices.set(tmpMat.elements, f * 16);
          rightHandValid[f] = 1;
          buildArticulatedHandJoints(tmpMat, 'right', Number(row.right_grasp ?? 0.5), rightHandJoints, f * 63);
        }

        projectedObject2D[f * 3 + 0] = Number(row.proj_u_norm ?? 0.5);
        projectedObject2D[f * 3 + 1] = Number(row.proj_v_norm ?? 0.5);
        projectedObject2D[f * 3 + 2] = Number(row.proj_r_norm ?? 0.07);
      }
    }
  }

  // Contacts table (supports both v2d_dataset JSON/Parquet and legacy contacts.parquet)
  const graspMask = new Uint8Array(numFrames);
  const penetrationMmPerFrame = new Float32Array(numFrames);
  const contactGapMmPerFrame = new Float32Array(numFrames);
  const contactFrameIndex = Array.from({ length: numFrames }, () => ({ offset: 0, count: 0 }));
  const cPos: number[] = [];
  const cNorm: number[] = [];
  const cSdf: number[] = [];
  const cSide: number[] = [];

  const contactsPath = tracksSpec?.contacts ?? manifest.assets?.contacts;
  const cRows = await readTableRows(files, contactsPath);
  if (cRows) {
    const byFrame = new Map<number, Record<string, unknown>[]>();
    for (const r of cRows) {
      const f = Number(r.frame_index ?? r.frame ?? 0);
      if (!byFrame.has(f)) byFrame.set(f, []);
      byFrame.get(f)!.push(r);
    }
    const objM = new THREE.Matrix4();
    const rotM = new THREE.Matrix3();
    const vPos = new THREE.Vector3();
    const vNorm = new THREE.Vector3();
    for (let f = 0; f < numFrames; f++) {
      const list = byFrame.get(f) ?? [];
      objM.fromArray(objectMatrices, f * 16);
      rotM.setFromMatrix4(objM);
      const start = cPos.length / 3;
      let maxPen = 0;
      let sumGap = 0;
      let activeRows = 0;
      for (const item of list) {
        if (item.target_points_json !== undefined) {
          // Canonical Python v2d_dataset contact row (one row per hand per frame)
          if (!item.active) continue;
          activeRows++;
          const sideCode = item.side === 'left' ? 0 : 1;
          const pen = Number(item.penetration_mm ?? 0);
          const gap = Number(item.gap_mm ?? 0);
          maxPen = Math.max(maxPen, pen);
          sumGap += gap;
          let pts: number[][] = [];
          let norms: number[][] = [];
          try {
            pts = typeof item.target_points_json === 'string'
              ? (JSON.parse(item.target_points_json) as number[][])
              : (item.target_points_json as number[][]);
          } catch {
            pts = [];
          }
          try {
            norms = typeof item.normal_vectors_json === 'string'
              ? (JSON.parse(item.normal_vectors_json) as number[][])
              : (item.normal_vectors_json as number[][]);
          } catch {
            norms = [];
          }
          for (let k = 0; k < pts.length; k++) {
            const p = pts[k];
            const n = norms[k] ?? [0, 1, 0];
            vPos.set(Number(p[0] ?? 0), Number(p[1] ?? 0), Number(p[2] ?? 0)).applyMatrix4(objM);
            vNorm.set(Number(n[0] ?? 0), Number(n[1] ?? 1), Number(n[2] ?? 0)).applyMatrix3(rotM).normalize();
            cPos.push(vPos.x, vPos.y, vPos.z);
            cNorm.push(vNorm.x, vNorm.y, vNorm.z);
            cSdf.push(pen > 0 ? -pen : gap);
            cSide.push(sideCode);
          }
        } else {
          activeRows++;
          cPos.push(Number(item.x ?? 0), Number(item.y ?? 0), Number(item.z ?? 0));
          cNorm.push(Number(item.nx ?? 0), Number(item.ny ?? 1), Number(item.nz ?? 0));
          const sdf = Number(item.signed_distance_mm ?? item.gap_mm ?? 0);
          cSdf.push(sdf);
          cSide.push(item.hand === 'left' || item.hand_side === 0 ? 0 : 1);
          if (sdf < 0) maxPen = Math.max(maxPen, -sdf);
          sumGap += Math.abs(sdf);
        }
      }
      const addedCount = cPos.length / 3 - start;
      contactFrameIndex[f] = { offset: start, count: addedCount };
      graspMask[f] = addedCount > 0 ? 1 : 0;
      penetrationMmPerFrame[f] = maxPen;
      contactGapMmPerFrame[f] = activeRows > 0 ? sumGap / activeRows : 0;
    }
  }

  const contacts: ContactBufferData = {
    frameIndex: contactFrameIndex,
    positions: new Float32Array(cPos),
    normals: new Float32Array(cNorm),
    signedDistanceMm: new Float32Array(cSdf),
    handSide: new Uint8Array(cSide),
    graspMask,
    penetrationMmPerFrame,
    contactGapMmPerFrame,
  };

  // Optional rollouts (supports both manifest.rollouts map and manifest.assets.rollouts array)
  const rollouts: RolloutTrajectory[] = [];
  const rolloutSpecs: Array<{ id: string; name: string; path: string }> = [];
  if (manifest.rollouts && typeof manifest.rollouts === 'object') {
    for (const [id, rPath] of Object.entries(manifest.rollouts)) {
      if (rPath) {
        rolloutSpecs.push({ id, name: id.replace(/_/g, ' '), path: rPath });
      }
    }
  }
  if (manifest.assets?.rollouts?.length) {
    rolloutSpecs.push(...manifest.assets.rollouts);
  }
  for (const rSpec of rolloutSpecs) {
    try {
      const rRows = await readTableRows(files, rSpec.path);
      if (!rRows) continue;
      const mats = new Float32Array(numFrames * 16);
      const valid = new Uint8Array(numFrames);
      const rewards = new Float32Array(numFrames);
      let hasReward = false;
      for (let i = 0; i < Math.min(rRows.length, numFrames); i++) {
        const row = rRows[i];
        const f = typeof row.frame_index === 'number' ? Math.min(numFrames - 1, Math.max(0, row.frame_index)) : i;
        const raw =
          poseRowToRowMajor16(row, 'object') ??
          poseRowToRowMajor16(row) ??
          extractMatrix16(row, 'obj_to_world') ??
          extractMatrix16(row, 'object');
        if (raw) {
          rigidRowMajorToThreeMatrix(raw, worldUp, tmpMat);
          mats.set(tmpMat.elements, f * 16);
          valid[f] = 1;
        }
        if (typeof row.reward === 'number') {
          rewards[f] = row.reward;
          hasReward = true;
        }
      }
      rollouts.push({
        id: rSpec.id,
        name: rSpec.name,
        objectMatrices: mats,
        valid,
        rewards: hasReward ? rewards : undefined,
      });
    } catch {
      // Ignore malformed rollout
    }
  }

  const trajectories: TrajectoryBuffers = {
    numFrames,
    fps,
    cameraMatrices,
    cameraValid,
    objectMatrices,
    objectStatus,
    reprojectionErrorPx,
    projectedObject2D,
    leftHandWristMatrices,
    leftHandValid,
    leftHandJoints,
    rightHandWristMatrices,
    rightHandValid,
    rightHandJoints,
    contacts,
    rollouts,
  };

  // Resolve asset paths across both v2d_dataset and legacy-v2 schemas
  const primaryObject = manifest.objects?.[0];
  const staticGaussiansPath =
    manifest.static_scene?.gaussians_spz ??
    manifest.static_scene?.gaussians_ply ??
    manifest.assets?.static_gaussians ??
    undefined;
  const objectGaussiansPath =
    primaryObject?.gaussians_spz ??
    primaryObject?.gaussians_ply ??
    manifest.assets?.object_gaussians ??
    undefined;
  const objectMeshPath =
    primaryObject?.visual_glb ??
    primaryObject?.visual_obj ??
    manifest.assets?.object_mesh ??
    undefined;
  const visualMeshPath =
    manifest.static_scene?.visual_mesh ?? manifest.assets?.visual_mesh ?? undefined;
  const collisionMeshPath =
    manifest.static_scene?.collision_mesh ?? manifest.assets?.collision_mesh ?? undefined;
  const sourceVideoPath =
    manifest.raw?.source_video ?? manifest.assets?.source_video ?? undefined;

  const blobUrls: string[] = [];
  const resolveAssetUrl = async (path?: string, mime?: string) => {
    if (!path) return undefined;
    const url = (await files.createBlobUrl(path, mime)) ?? undefined;
    if (url && url.startsWith('blob:')) blobUrls.push(url);
    return url;
  };

  // SPZ is already baked. If an older bundle retained both files, recover
  // from the original PLY only when it actually carries GW filter radii.
  let staticPath = staticGaussiansPath;
  const original = manifest.static_scene?.gaussians_ply;
  let recovered: Uint8Array | undefined;
  if (original && original !== staticPath && Number(manifest.metadata?.scene_export_version ?? 0) < 2) {
    const source = await files.getBytes(original);
    if (source) {
      const ready = prepareSplatPly(source);
      if (ready !== source) {
        staticPath = original;
        recovered = ready;
      }
    }
  }
  const streamUrl = (path?: string) =>
    path?.toLowerCase().endsWith('.ply') ? undefined : resolveAssetUrl(path);
  const staticSplatUrl = await streamUrl(staticPath);
  const staticSplatFileName = staticPath?.split('/').pop();
  const objectSplatUrl = await streamUrl(objectGaussiansPath);
  const objectSplatFileName = objectGaussiansPath?.split('/').pop();

  let staticSplats: GaussianSplatData | undefined;
  if (!staticSplatUrl && staticPath) {
    const bytes = recovered ?? await files.getBytes(staticPath);
    if (bytes) {
      staticSplats = {
        count: 0,
        positions: new Float32Array(0),
        scales: new Float32Array(0),
        rotations: new Float32Array(0),
        opacities: new Float32Array(0),
        colors: new Float32Array(0),
        shDegree: 0,
        rawBytes: !recovered && staticPath.toLowerCase().endsWith('.ply') ? prepareSplatPly(bytes) : bytes,
        fileName: staticSplatFileName ?? staticPath,
      };
    }
  }

  let objectSplats: GaussianSplatData | undefined;
  if (!objectSplatUrl && objectGaussiansPath) {
    const bytes = await files.getBytes(objectGaussiansPath);
    if (bytes) {
      objectSplats = {
        count: 0,
        positions: new Float32Array(0),
        scales: new Float32Array(0),
        rotations: new Float32Array(0),
        opacities: new Float32Array(0),
        colors: new Float32Array(0),
        shDegree: 0,
        rawBytes: objectGaussiansPath.toLowerCase().endsWith('.ply') ? prepareSplatPly(bytes) : bytes,
        fileName: objectSplatFileName ?? objectGaussiansPath,
      };
    }
  }

  const objectMeshUrl = await resolveAssetUrl(objectMeshPath);
  const visualMeshUrl = await resolveAssetUrl(visualMeshPath);
  const collisionMeshUrl = await resolveAssetUrl(collisionMeshPath);
  const sourceVideoUrl = await resolveAssetUrl(sourceVideoPath, 'video/mp4');

  // Compute live summary quality metrics from loaded trajectories/contacts when not in manifest
  let observedCount = 0;
  let handAssistedCount = 0;
  let missingCount = 0;
  let errSum = 0;
  const sortedErr = Array.from(reprojectionErrorPx).filter(Number.isFinite).sort((a, b) => a - b);
  for (let f = 0; f < numFrames; f++) {
    if (Number.isFinite(reprojectionErrorPx[f])) errSum += reprojectionErrorPx[f];
    const st = objectStatus[f];
    if (st === TRACKING_STATUS.OBSERVED) observedCount++;
    else if (st === TRACKING_STATUS.PROPAGATED_HAND || st === TRACKING_STATUS.PROPAGATED_HOLD) handAssistedCount++;
    else if (st === TRACKING_STATUS.MISSING) missingCount++;
  }
  let gapSum = 0;
  let gapCount = 0;
  let maxPenAll = 0;
  for (let f = 0; f < numFrames; f++) {
    if (graspMask[f]) {
      gapSum += contactGapMmPerFrame[f];
      gapCount++;
    }
    if (penetrationMmPerFrame[f] > maxPenAll) maxPenAll = penetrationMmPerFrame[f];
  }

  const quality: QualityMetricsSummary = {
    reprojectionErrorMeanPx:
      manifest.quality?.reprojectionErrorMeanPx ?? (sortedErr.length ? errSum / sortedErr.length : NaN),
    reprojectionErrorP95Px:
      manifest.quality?.reprojectionErrorP95Px ??
      sortedErr[Math.min(sortedErr.length - 1, Math.floor(sortedErr.length * 0.95))] ??
      NaN,
    contactGapMeanMm:
      manifest.quality?.contactGapMeanMm ?? (gapCount > 0 ? gapSum / gapCount : 0.8),
    maxPenetrationMm: manifest.quality?.maxPenetrationMm ?? maxPenAll,
    observedRatio: manifest.quality?.observedRatio ?? observedCount / Math.max(1, numFrames),
    handAssistedRatio:
      manifest.quality?.handAssistedRatio ?? handAssistedCount / Math.max(1, numFrames),
    missingFrames: manifest.quality?.missingFrames ?? missingCount,
    psnrDb: manifest.quality?.psnrDb,
    gravityAligned:
      manifest.quality?.gravityAligned ?? manifest.static_scene?.gravity_aligned ?? true,
  };

  return {
    id: manifest.scene_id || manifest.dataset_id || 'dataset-v2',
    name:
      manifest.name ||
      (manifest.dataset_id ? manifest.dataset_id.replace(/_/g, ' ') : fallbackName),
    sourceKind: 'dataset-v2',
    worldUp,
    intrinsics,
    lighting,
    quality,
    trajectories,
    staticSplats,
    staticSplatUrl,
    staticSplatFileName,
    objectSplats,
    objectSplatUrl,
    objectSplatFileName,
    objectMeshUrl,
    objectMeshFormat: objectMeshPath?.endsWith('.obj') ? 'obj' : 'glb',
    visualMeshUrl,
    visualMeshFormat: visualMeshPath?.endsWith('.ply')
      ? 'ply'
      : visualMeshPath?.endsWith('.obj')
        ? 'obj'
        : 'glb',
    collisionMeshUrl,
    collisionMeshFormat: collisionMeshPath?.endsWith('.obj') ? 'obj' : 'glb',
    sourceVideoUrl,
    blobUrls,
  };
}

/**
 * Load the default scene pack:
 * - Honors `?scene=sample` or `?scene=bakery` URL query param when running in a browser.
 * - Defaults to the real reconstructed Jianzhi dataset (`/bakery_weigh_dough.h2s`) when present,
 *   falling back to `/sample_scene.h2s` and then the procedural tabletop manipulation scene.
 */
export async function loadDefaultSampleDataset(): Promise<LoadedSceneDataset> {
  const candidates: Array<{ url: string; label: string }> = [
    { url: '/bakery_weigh_dough.h2s', label: 'Jianzhi: Bakery Weigh Dough (Real 420K 3DGS)' },
    { url: '/sample_scene.h2s', label: 'Sample Scene Pack' },
  ];
  if (typeof window !== 'undefined') {
    const sceneParam = new URLSearchParams(window.location.search).get('scene');
    if (sceneParam === 'sample') {
      candidates.reverse();
    }
  }
  for (const cand of candidates) {
    try {
      const fileMap = createUrlFileMap(cand.url);
      const txt = await fileMap.getText('dataset.json');
      if (txt) {
        return await loadDatasetV2FromFileMap(fileMap, cand.label);
      }
    } catch {
      // Try next candidate
    }
  }
  return buildProceduralSampleScene();
}

/**
 * Load a local directory (from File System Access API or Drag-and-Drop) with automatic
 * detection of Scene Dataset v2 (`dataset.json`) vs Legacy Bundle (`manifest.json` + `result.npz`).
 */
export async function loadFromFileEntries(
  entries: Array<{ path: string; file: File }>,
  folderName = 'Imported Scene',
): Promise<LoadedSceneDataset> {
  const fileMap = createFileListMap(entries);
  const paths = fileMap.listPaths();

  if (paths.includes('dataset.json')) {
    return loadDatasetV2FromFileMap(fileMap, folderName);
  }
  if (paths.includes('manifest.json') || paths.includes('result.npz')) {
    return loadLegacyBundle(fileMap, folderName);
  }

  // Single dropped .spz / .ply / .glb quick-preview mode!
  const splatPath = paths.find((p) => p.endsWith('.spz') || p.endsWith('.ply'));
  if (splatPath) {
    const base = await buildProceduralSampleScene();
    const bytes = await fileMap.getBytes(splatPath);
    if (bytes) {
      base.staticSplats = await parseSplatAsset(bytes, splatPath, 'y');
      base.name = `${splatPath} (Quick Splat View)`;
    }
    return base;
  }

  throw new Error(
    'Unrecognized folder format. Expected a Scene Dataset v2 (`dataset.json`) or legacy bundle (`manifest.json` + `result.npz`).',
  );
}

/**
 * Open a local dataset directory using the browser File System Access API (`window.showDirectoryPicker`).
 */
export async function pickLocalDirectory(): Promise<{
  name: string;
  entries: Array<{ path: string; file: File }>;
} | null> {
  const picker = (
    window as unknown as {
      showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle>;
    }
  ).showDirectoryPicker;
  if (!picker) {
    return null;
  }

  const rootHandle = await picker();
  const entries: Array<{ path: string; file: File }> = [];

  async function walk(dir: FileSystemDirectoryHandle, prefix: string): Promise<void> {
    const iter = (
      dir as unknown as {
        entries: () => AsyncIterable<[string, FileSystemHandle]>;
      }
    ).entries();
    for await (const [name, handle] of iter) {
      const fullPath = prefix ? `${prefix}/${name}` : name;
      if (handle.kind === 'file') {
        const file = await (handle as FileSystemFileHandle).getFile();
        entries.push({ path: fullPath, file });
      } else if (handle.kind === 'directory') {
        await walk(handle as FileSystemDirectoryHandle, fullPath);
      }
    }
  }

  await walk(rootHandle, '');
  return { name: rootHandle.name, entries };
}

/**
 * Recursively collect files from a drag-and-drop DataTransferItemList (supports folders via webkitGetAsEntry).
 */
export async function collectDroppedFiles(
  dataTransfer: DataTransfer,
): Promise<{ name: string; entries: Array<{ path: string; file: File }> }> {
  const entries: Array<{ path: string; file: File }> = [];
  let rootName = 'Dropped Scene';

  const items = Array.from(dataTransfer.items ?? []);
  const webkitEntries = items
    .map((item) =>
      (item as DataTransferItem & { webkitGetAsEntry?: () => FileSystemEntry | null }).webkitGetAsEntry?.(),
    )
    .filter((e): e is FileSystemEntry => Boolean(e));

  if (webkitEntries.length > 0) {
    rootName = webkitEntries[0].name || rootName;

    const readEntry = async (entry: FileSystemEntry, prefix: string): Promise<void> => {
      if (entry.isFile) {
        const file = await new Promise<File>((resolve, reject) => {
          (entry as FileSystemFileEntry).file(resolve, reject);
        });
        entries.push({ path: prefix ? `${prefix}/${entry.name}` : entry.name, file });
      } else if (entry.isDirectory) {
        const reader = (entry as FileSystemDirectoryEntry).createReader();
        const children = await new Promise<FileSystemEntry[]>((resolve, reject) => {
          const all: FileSystemEntry[] = [];
          const step = () => {
            reader.readEntries((batch) => {
              if (batch.length === 0) resolve(all);
              else {
                all.push(...batch);
                step();
              }
            }, reject);
          };
          step();
        });
        const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
        for (const child of children) {
          await readEntry(child, nextPrefix);
        }
      }
    };

    for (const e of webkitEntries) {
      await readEntry(e, '');
    }
    return { name: rootName, entries };
  }

  const files = Array.from(dataTransfer.files ?? []);
  for (const file of files) {
    entries.push({
      path: (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name,
      file,
    });
  }
  return { name: rootName, entries };
}
