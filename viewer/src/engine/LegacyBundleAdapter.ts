import * as THREE from 'three';
import {
  TRACKING_STATUS,
  type CameraIntrinsics,
  type ContactBufferData,
  type EnvLightingConfig,
  type GaussianSplatData,
  type LoadedSceneDataset,
  type QualityMetricsSummary,
  type TrajectoryBuffers,
} from '../types/dataset';
import { opencvCamToWorldToThreeMatrix, rigidRowMajorToThreeMatrix } from './cameraMath';
import { parseNpz } from './npyParser';
import { parseSplatPly } from './plyParser';
import { buildArticulatedHandJoints } from './ProceduralSampleScene';

export interface VirtualFileMap {
  /** Keys are lower-cased relative POSIX paths, e.g. "manifest.json", "result.npz" */
  getBytes: (relativePath: string) => Promise<Uint8Array | null>;
  getText: (relativePath: string) => Promise<string | null>;
  createBlobUrl: (relativePath: string, mime?: string) => Promise<string | null>;
  listPaths: () => string[];
}

export interface LegacyManifest {
  schema_version?: number;
  n_frames?: number;
  fps?: number;
  result_npz?: string;
  world_coordinate_convention?: {
    z_axis?: string;
    gravity_axis?: string;
  };
  gravity_alignment?: {
    target?: string;
  };
  mesh?: {
    mesh?: string;
    materials?: string[];
  };
  static_scene?: {
    gaussians_ply?: string;
    mesh_ply?: string;
    mesh_obj?: string;
    collision_mesh?: string;
  };
  sources?: {
    object_tracking?: {
      backend?: string;
      counts?: Record<string, number>;
    };
  };
}

/**
 * Converts a legacy Human2Sim `result_slam_gravity_aligned/` bundle
 * (`manifest.json` + `result.npz` + optional `contacts.npz` + `mesh.obj` + `scene_gaussians.ply`)
 * into a unified `LoadedSceneDataset` directly in the browser!
 */
export async function loadLegacyBundle(
  files: VirtualFileMap,
  folderName = 'Legacy Reconstruction Bundle',
): Promise<LoadedSceneDataset> {
  const manifestRaw = await files.getText('manifest.json');
  const manifest: LegacyManifest = manifestRaw ? JSON.parse(manifestRaw) : {};

  const npzName = manifest.result_npz || 'result.npz';
  const npzBytes = await files.getBytes(npzName);
  if (!npzBytes) {
    throw new Error(`Legacy bundle missing ${npzName}`);
  }

  const npz = await parseNpz(npzBytes);
  const camArr = npz['camera_to_world_transform'];
  const objArr = npz['object_to_world_transform'];
  if (!camArr && !objArr) {
    throw new Error('result.npz missing both camera_to_world_transform and object_to_world_transform');
  }

  const numFrames = manifest.n_frames || camArr?.shape[0] || objArr?.shape[0] || 1;
  const fps = manifest.fps || 30;
  const isZUp =
    manifest.world_coordinate_convention?.z_axis === 'up' ||
    manifest.gravity_alignment?.target === 'z_up';
  const worldUp: 'y' | 'z' = isZUp ? 'z' : 'y';

  // Intrinsics
  const intrData = npz['camera_intrinsics']?.data;
  const fx = intrData && intrData.length >= 4 ? Number(intrData[0]) : 720;
  const fy = intrData && intrData.length >= 4 ? Number(intrData[1]) : 720;
  const cx = intrData && intrData.length >= 4 ? Number(intrData[2]) : 640;
  const cy = intrData && intrData.length >= 4 ? Number(intrData[3]) : 360;
  const intrinsics: CameraIntrinsics = {
    fx,
    fy,
    cx,
    cy,
    width: Math.max(2, Number(npz['camera_image_size']?.data[0] ?? npz['image_size']?.data[1] ?? Math.round(cx * 2))),
    height: Math.max(2, Number(npz['camera_image_size']?.data[1] ?? npz['image_size']?.data[0] ?? Math.round(cy * 2))),
    near: 0.02,
    far: 80,
  };

  const cameraMatrices = new Float32Array(numFrames * 16);
  const cameraValid = new Uint8Array(numFrames);
  const objectMatrices = new Float32Array(numFrames * 16);
  const objectStatus = new Uint8Array(numFrames);
  const reprojectionErrorPx = new Float32Array(numFrames).fill(NaN);
  const projectedObject2D = new Float32Array(numFrames * 3);

  const leftHandWristMatrices = new Float32Array(numFrames * 16);
  const leftHandValid = new Uint8Array(numFrames);
  const leftHandJoints = new Float32Array(numFrames * 21 * 3);
  const rightHandWristMatrices = new Float32Array(numFrames * 16);
  const rightHandValid = new Uint8Array(numFrames);
  const rightHandJoints = new Float32Array(numFrames * 21 * 3);

  const camValidArr = npz['camera_is_valid']?.data;
  const objValidArr = npz['object_is_valid']?.data;
  const leftWristArr = npz['hand_left_wrist_to_world_transform']?.data;
  const leftValidArr = npz['hand_left_is_valid']?.data;
  const rightWristArr = npz['hand_right_wrist_to_world_transform']?.data;
  const rightValidArr = npz['hand_right_is_valid']?.data;

  const tmpMat = new THREE.Matrix4();
  const row16 = new Float32Array(16);
  let observedCount = 0;
  let missingCount = 0;

  for (let f = 0; f < numFrames; f++) {
    // Camera
    if (camArr && camArr.data.length >= (f + 1) * 16) {
      for (let k = 0; k < 16; k++) row16[k] = Number(camArr.data[f * 16 + k]);
      opencvCamToWorldToThreeMatrix(row16, worldUp, tmpMat);
      cameraMatrices.set(tmpMat.elements, f * 16);
      cameraValid[f] = camValidArr ? (camValidArr[f] ? 1 : 0) : 1;
    } else {
      tmpMat.identity();
      cameraMatrices.set(tmpMat.elements, f * 16);
      cameraValid[f] = 1;
    }

    // Object
    const objIsValid = objValidArr ? Boolean(objValidArr[f]) : true;
    if (objArr && objArr.data.length >= (f + 1) * 16) {
      for (let k = 0; k < 16; k++) row16[k] = Number(objArr.data[f * 16 + k]);
      rigidRowMajorToThreeMatrix(row16, worldUp, tmpMat);
      objectMatrices.set(tmpMat.elements, f * 16);
    } else {
      tmpMat.identity();
      objectMatrices.set(tmpMat.elements, f * 16);
    }

    if (objIsValid) {
      objectStatus[f] = TRACKING_STATUS.OBSERVED;
      observedCount++;
    } else {
      objectStatus[f] = TRACKING_STATUS.MISSING;
      missingCount++;
    }

    // Left hand
    if (leftWristArr && leftWristArr.length >= (f + 1) * 16 && (!leftValidArr || leftValidArr[f])) {
      for (let k = 0; k < 16; k++) row16[k] = Number(leftWristArr[f * 16 + k]);
      rigidRowMajorToThreeMatrix(row16, worldUp, tmpMat);
      leftHandWristMatrices.set(tmpMat.elements, f * 16);
      leftHandValid[f] = 1;
      buildArticulatedHandJoints(tmpMat, 'left', 0.35, leftHandJoints, f * 63);
    } else {
      tmpMat.identity();
      leftHandWristMatrices.set(tmpMat.elements, f * 16);
      leftHandValid[f] = 0;
    }

    // Right hand
    if (rightWristArr && rightWristArr.length >= (f + 1) * 16 && (!rightValidArr || rightValidArr[f])) {
      for (let k = 0; k < 16; k++) row16[k] = Number(rightWristArr[f * 16 + k]);
      rigidRowMajorToThreeMatrix(row16, worldUp, tmpMat);
      rightHandWristMatrices.set(tmpMat.elements, f * 16);
      rightHandValid[f] = 1;
      buildArticulatedHandJoints(tmpMat, 'right', 0.45, rightHandJoints, f * 63);
    } else {
      tmpMat.identity();
      rightHandWristMatrices.set(tmpMat.elements, f * 16);
      rightHandValid[f] = 0;
    }

    projectedObject2D[f * 3 + 0] = 0.5;
    projectedObject2D[f * 3 + 1] = 0.5;
    projectedObject2D[f * 3 + 2] = 0.08;
  }

  // Optional contacts.npz
  const graspMask = new Uint8Array(numFrames);
  const penetrationMmPerFrame = new Float32Array(numFrames);
  const contactGapMmPerFrame = new Float32Array(numFrames);
  const contactFrameIndex = Array.from({ length: numFrames }, () => ({ offset: 0, count: 0 }));
  const contactsBytes = await files.getBytes('contacts.npz');
  if (contactsBytes) {
    try {
      const cNpz = await parseNpz(contactsBytes);
      const leftC = cNpz['left_in_contact']?.data;
      const rightC = cNpz['right_in_contact']?.data;
      for (let f = 0; f < numFrames; f++) {
        if ((leftC && leftC[f]) || (rightC && rightC[f])) {
          graspMask[f] = 1;
        }
      }
    } catch {
      // Optional contacts parse failure is non-fatal
    }
  }

  const contacts: ContactBufferData = {
    frameIndex: contactFrameIndex,
    positions: new Float32Array(0),
    normals: new Float32Array(0),
    signedDistanceMm: new Float32Array(0),
    handSide: new Uint8Array(0),
    graspMask,
    penetrationMmPerFrame,
    contactGapMmPerFrame,
  };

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
    rollouts: [],
  };

  // Optional assets
  const blobUrls: string[] = [];
  let staticSplats: GaussianSplatData | undefined;
  const gsplatPath = manifest.static_scene?.gaussians_ply || 'scene_gaussians.ply';
  const gsplatBytes = await files.getBytes(gsplatPath);
  if (gsplatBytes) {
    staticSplats = parseSplatPly(gsplatBytes, gsplatPath, worldUp);
  }

  const objMeshName = manifest.mesh?.mesh || 'mesh.obj';
  const objectMeshUrl = (await files.createBlobUrl(objMeshName, 'text/plain')) ?? undefined;
  if (objectMeshUrl) blobUrls.push(objectMeshUrl);

  const mtlName = manifest.mesh?.materials?.[0] || 'material.mtl';
  const objectMtlUrl = (await files.createBlobUrl(mtlName, 'text/plain')) ?? undefined;
  if (objectMtlUrl) blobUrls.push(objectMtlUrl);

  const visualPath = manifest.static_scene?.mesh_obj || manifest.static_scene?.mesh_ply || 'scene_mesh.obj';
  const visualMeshUrl = (await files.createBlobUrl(visualPath)) ?? undefined;
  if (visualMeshUrl) blobUrls.push(visualMeshUrl);

  const collPath = manifest.static_scene?.collision_mesh || 'scene_collision_mesh.obj';
  const collisionMeshUrl = (await files.createBlobUrl(collPath)) ?? undefined;
  if (collisionMeshUrl) blobUrls.push(collisionMeshUrl);

  const videoPath = files.listPaths().find((p) => p.endsWith('.mp4') || p.endsWith('.webm'));
  const sourceVideoUrl = videoPath ? ((await files.createBlobUrl(videoPath, 'video/mp4')) ?? undefined) : undefined;
  if (sourceVideoUrl) blobUrls.push(sourceVideoUrl);

  const lighting: EnvLightingConfig = {
    dominantLight: {
      direction: [1.5, 3.0, 1.5],
      color: [1.0, 0.98, 0.94],
      intensity: 2.6,
      castShadow: true,
    },
    ambient: {
      skyColor: [0.7, 0.78, 0.92],
      groundColor: [0.22, 0.2, 0.18],
      intensity: 0.75,
    },
    exposure: 1.0,
    iblPreset: 'studio',
  };

  const quality: QualityMetricsSummary = {
    reprojectionErrorMeanPx: NaN,
    reprojectionErrorP95Px: NaN,
    contactGapMeanMm: 1.5,
    maxPenetrationMm: 0.0,
    observedRatio: numFrames > 0 ? observedCount / numFrames : 0,
    handAssistedRatio: 0,
    missingFrames: missingCount,
    gravityAligned: isZUp,
  };

  return {
    id: `legacy-${folderName.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`,
    name: `${folderName} (Legacy Bundle)`,
    sourceKind: 'legacy-bundle',
    worldUp,
    intrinsics,
    lighting,
    quality,
    trajectories,
    staticSplats,
    objectMeshUrl,
    objectMeshFormat: objectMeshUrl ? 'obj' : undefined,
    objectMtlUrl,
    visualMeshUrl,
    visualMeshFormat: visualPath.endsWith('.ply') ? 'ply' : visualPath.endsWith('.glb') ? 'glb' : 'obj',
    collisionMeshUrl,
    collisionMeshFormat: collPath.endsWith('.glb') ? 'glb' : 'obj',
    sourceVideoUrl,
    blobUrls,
  };
}
