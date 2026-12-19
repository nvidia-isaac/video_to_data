export type StudioMode = 'replay' | 'inspect' | 'compare';
export type CameraPreset = 'orbit' | 'egocam' | 'follow';
export type RendererBackend = 'spark-webgl2';
export type CompareLayout = 'split' | 'side-by-side' | 'onion';
export type CompareSource =
  | 'video'
  | '3dgs-pbr'
  | 'visual-mesh'
  | 'collision-mesh'
  | 'object-3dgs'
  | 'sim-rollout';

export type HandShadingMode = 'skin' | 'translucent' | 'wireframe' | 'heatmap';

export const TRACKING_STATUS = {
  OBSERVED: 0,
  REACQUIRED: 1,
  PROPAGATED_HAND: 2,
  PROPAGATED_HOLD: 3,
  INTERPOLATED: 4,
  MISSING: 5,
} as const;

export type TrackingStatusCode = (typeof TRACKING_STATUS)[keyof typeof TRACKING_STATUS];
export type TrackingStatusName = keyof typeof TRACKING_STATUS;

export const TRACKING_STATUS_NAMES: readonly TrackingStatusName[] = [
  'OBSERVED',
  'REACQUIRED',
  'PROPAGATED_HAND',
  'PROPAGATED_HOLD',
  'INTERPOLATED',
  'MISSING',
] as const;

export const TRACKING_STATUS_COLORS: Record<TrackingStatusName, string> = {
  OBSERVED: '#22C55E',
  REACQUIRED: '#38BDF8',
  PROPAGATED_HAND: '#F59E0B',
  PROPAGATED_HOLD: '#A78BFA',
  INTERPOLATED: '#EC4899',
  MISSING: '#EF4444',
};

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
  near?: number;
  far?: number;
}

export interface EnvLightingConfig {
  dominantLight: {
    direction: [number, number, number];
    color: [number, number, number];
    intensity: number;
    castShadow?: boolean;
  };
  ambient: {
    skyColor: [number, number, number];
    groundColor: [number, number, number];
    intensity: number;
  };
  exposure?: number;
  iblPreset?: 'studio' | 'warehouse' | 'neutral';
}

export interface QualityMetricsSummary {
  reprojectionErrorMeanPx: number;
  reprojectionErrorP95Px: number;
  contactGapMeanMm: number;
  maxPenetrationMm: number;
  observedRatio: number;
  handAssistedRatio: number;
  missingFrames: number;
  psnrDb?: number;
  gravityAligned: boolean;
}

export interface DatasetV2Manifest {
  schema_version: string | number;
  scene_id?: string;
  dataset_id?: string;
  name?: string;
  description?: string;
  fps: number;
  num_frames: number;
  world_up?: 'y' | 'z' | 'y_up' | 'z_up';
  camera?:
    | {
        intrinsics: CameraIntrinsics;
        pose_convention?: 'camera_to_world' | 'world_to_camera';
        coord_convention?: 'opencv' | 'opengl';
      }
    | (CameraIntrinsics & {
        distortion_model?: string;
        distortion_params?: number[];
        pose_convention?: 'camera_to_world' | 'world_to_camera';
        coord_convention?: 'opencv' | 'opengl';
      });
  static_scene?: {
    gaussians_spz?: string | null;
    gaussians_ply?: string | null;
    visual_mesh?: string | null;
    collision_mesh?: string | null;
    env_lighting?: string | null;
    method?: string;
    gravity_aligned?: boolean;
  };
  objects?: Array<{
    object_id: string;
    name?: string;
    visual_glb?: string | null;
    visual_obj?: string | null;
    collision_hulls?: string | null;
    gaussians_spz?: string | null;
    gaussians_ply?: string | null;
    scale_baked?: [number, number, number];
  }>;
  hands?: string[];
  tracks?: Record<string, string | null | undefined>;
  rollouts?: Record<string, string | null | undefined>;
  raw?: {
    source_video?: string | null;
  };
  assets?: {
    static_gaussians?: string;
    visual_mesh?: string;
    collision_mesh?: string;
    object_mesh?: string;
    object_gaussians?: string;
    source_video?: string;
    env_lighting?: string;
    trajectories?: string;
    contacts?: string;
    metrics?: string;
    depth_points?: string;
    rollouts?: Array<{ id: string; name: string; path: string }>;
  };
  quality?: Partial<QualityMetricsSummary>;
  metadata?: Record<string, unknown>;
}

export interface GaussianSplatData {
  count: number;
  /** XYZ positions in scene space: length = count * 3 */
  positions: Float32Array;
  /** Linear scale (exp(logScale)): length = count * 3 */
  scales: Float32Array;
  /** Normalized quaternion [x, y, z, w]: length = count * 4 */
  rotations: Float32Array;
  /** Sigmoid opacity in [0, 1]: length = count */
  opacities: Float32Array;
  /** Linear / sRGB base color RGB in [0, 1]: length = count * 3 */
  colors: Float32Array;
  shDegree: number;
  /** Optional higher-order SH coefficients */
  shRest?: Float32Array;
  /** Original raw file bytes for Spark.js SplatMesh fast-path */
  rawBytes?: Uint8Array;
  fileName?: string;
}

export interface ContactEventFrame {
  /** Start offset in flat arrays */
  offset: number;
  /** Number of active contact points in this frame */
  count: number;
}

export interface ContactBufferData {
  frameIndex: ContactEventFrame[];
  /** Contact world XYZ: length = totalContacts * 3 */
  positions: Float32Array;
  /** Contact normal XYZ: length = totalContacts * 3 */
  normals: Float32Array;
  /** Signed distance in mm (negative = penetration, positive = gap) */
  signedDistanceMm: Float32Array;
  /** 0 = left hand, 1 = right hand */
  handSide: Uint8Array;
  /** Per-frame grasp mask (1 = active grasp, 0 = none) */
  graspMask: Uint8Array;
  /** Per-frame max penetration depth in mm (positive value for chart) */
  penetrationMmPerFrame: Float32Array;
  /** Per-frame mean contact gap in mm */
  contactGapMmPerFrame: Float32Array;
}

export interface RolloutTrajectory {
  id: string;
  name: string;
  /** Object 4x4 column-major matrices per frame: length = numFrames * 16 */
  objectMatrices: Float32Array;
  /** Per-frame validity */
  valid: Uint8Array;
  /** Optional success score or reward per frame */
  rewards?: Float32Array;
}

export interface DepthPointCloudBuffer {
  maxPointsPerFrame: number;
  /** Flattened XYZ per frame: numFrames * maxPointsPerFrame * 3 */
  positions: Float32Array;
  /** Flattened RGB per frame in [0..1]: numFrames * maxPointsPerFrame * 3 */
  colors: Float32Array;
  /** Valid point count for each frame */
  counts: Uint32Array;
}

export interface TrajectoryBuffers {
  numFrames: number;
  fps: number;
  /** Camera-to-world 4x4 column-major Three.js matrices: length = numFrames * 16 */
  cameraMatrices: Float32Array;
  cameraValid: Uint8Array;
  /** Dynamic object 4x4 column-major Three.js matrices: length = numFrames * 16 */
  objectMatrices: Float32Array;
  objectStatus: Uint8Array;
  /** Per-frame 2D reprojection error in pixels */
  reprojectionErrorPx: Float32Array;
  /** Optional 2D projected object bounding box or centroid [u, v, r] normalized 0..1 */
  projectedObject2D: Float32Array;
  /** Left hand wrist-to-world 4x4 column-major Three.js matrices: length = numFrames * 16 */
  leftHandWristMatrices: Float32Array;
  leftHandValid: Uint8Array;
  /** Left hand 21 joint local/world positions: length = numFrames * 21 * 3 */
  leftHandJoints: Float32Array;
  /** Right hand wrist-to-world 4x4 column-major Three.js matrices */
  rightHandWristMatrices: Float32Array;
  rightHandValid: Uint8Array;
  /** Right hand 21 joint positions: length = numFrames * 21 * 3 */
  rightHandJoints: Float32Array;
  contacts: ContactBufferData;
  rollouts: RolloutTrajectory[];
  depthPoints?: DepthPointCloudBuffer;
}

export interface LoadedSceneDataset {
  id: string;
  name: string;
  sourceKind: 'dataset-v2' | 'legacy-bundle' | 'procedural-sample';
  worldUp: 'y' | 'z';
  intrinsics: CameraIntrinsics;
  lighting: EnvLightingConfig;
  quality: QualityMetricsSummary;
  trajectories: TrajectoryBuffers;
  staticSplats?: GaussianSplatData;
  staticSplatUrl?: string;
  staticSplatFileName?: string;
  objectSplats?: GaussianSplatData;
  objectSplatUrl?: string;
  objectSplatFileName?: string;
  /** Object URLs (revoked on scene disposal) */
  objectMeshUrl?: string;
  objectMeshFormat?: 'glb' | 'obj';
  objectMtlUrl?: string;
  visualMeshUrl?: string;
  visualMeshFormat?: 'glb' | 'obj' | 'ply';
  collisionMeshUrl?: string;
  collisionMeshFormat?: 'glb' | 'obj' | 'ply';
  sourceVideoUrl?: string;
  /** Raw parsed geometry fallback when built procedurally or from PLY/OBJ blobs */
  proceduralPreset?: 'tabletop-mug';
  /** Blob URLs created during load so ResourceManager can revoke them cleanly */
  blobUrls: string[];
}

export interface LayerVisibility {
  staticGaussians: boolean;
  shadowCatcher: boolean;
  visualMesh: boolean;
  collisionMesh: boolean;
  dynamicObject: boolean;
  objectAsGaussians: boolean;
  hands: boolean;
  contacts: boolean;
  trajectories: boolean;
  cameraFrustum: boolean;
  depthPointCloud: boolean;
  simRollout: boolean;
  reprojection2D: boolean;
}

export interface FrameDiagnosticsSnapshot {
  frame: number;
  timeSec: number;
  status: TrackingStatusName;
  reprojectionErrorPx: number;
  contactGapMm: number;
  penetrationMm: number;
  activeContacts: number;
  leftHandVisible: boolean;
  rightHandVisible: boolean;
}
