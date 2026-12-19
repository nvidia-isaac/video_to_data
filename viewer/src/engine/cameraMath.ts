import * as THREE from 'three';
import type { CameraIntrinsics } from '../types/dataset';

/**
 * Rotation matrix converting Z-up world coordinates (x=right, y=forward, z=up)
 * to Three.js Y-up world coordinates (x=right, y=up, z=backward):
 *   x' = x
 *   y' = z
 *   z' = -y
 * This is a rigid -90 deg rotation around +X (det = +1).
 */
export const Z_UP_TO_Y_UP = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 0, 1, 0,
  0, -1, 0, 0,
  0, 0, 0, 1,
);

/**
 * Diagonal flip matrix converting OpenCV camera local coordinates
 * (+X right, +Y down, +Z forward) to Three.js / OpenGL camera local coordinates
 * (+X right, +Y up, -Z forward).
 * Note: diag(1, -1, -1, 1) has det = +1 (a 180 deg rotation around X).
 */
export const OPENCV_TO_OPENGL_CAM = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, -1, 0, 0,
  0, 0, -1, 0,
  0, 0, 0, 1,
);

/**
 * Build an exact asymmetric pinhole projection matrix matching real camera intrinsics
 * (fx, fy, cx, cy, width, height) in OpenGL/Three.js NDC [-1, 1] x [-1, 1] x [-1, 1].
 *
 * Optionally adjusts the horizontal or vertical frustum extent to fit a target viewport
 * aspect ratio using 'contain' (letterbox) or 'cover' (crop) semantics while keeping
 * the exact principal point offset (cx, cy).
 */
export function buildPinholeProjectionMatrix(
  intrinsics: CameraIntrinsics,
  near = intrinsics.near ?? 0.02,
  far = intrinsics.far ?? 100.0,
  viewportAspect?: number,
  fitMode: 'stretch' | 'contain' | 'cover' = 'contain',
  out = new THREE.Matrix4(),
): THREE.Matrix4 {
  const { fx, fy, cx, cy, width, height } = intrinsics;
  if (fx <= 0 || fy <= 0 || width <= 0 || height <= 0) {
    throw new Error(`Invalid camera intrinsics: fx=${fx}, fy=${fy}, width=${width}, height=${height}`);
  }

  let scaleX = 1.0;
  let scaleY = 1.0;

  if (viewportAspect && viewportAspect > 0 && fitMode !== 'stretch') {
    const imageAspect = width / height;
    if (fitMode === 'contain') {
      if (viewportAspect > imageAspect) {
        scaleX = viewportAspect / imageAspect;
      } else {
        scaleY = imageAspect / viewportAspect;
      }
    } else if (fitMode === 'cover') {
      if (viewportAspect > imageAspect) {
        scaleY = imageAspect / viewportAspect;
      } else {
        scaleX = viewportAspect / imageAspect;
      }
    }
  }

  // Sensor plane bounds at z = -near in Three.js camera space (+X right, +Y up, -Z forward).
  // Pixel (0, 0) is top-left: x_cam = (0 - cx)/fx, y_cam = -(0 - cy)/fy = +cy/fy.
  // Pixel (W, H) is bottom-right: x_cam = (W - cx)/fx, y_cam = -(H - cy)/fy.
  const centerX = ((width * 0.5 - cx) / fx) * near;
  const halfW = ((width * 0.5) / fx) * near * scaleX;
  const left = centerX - halfW;
  const right = centerX + halfW;

  const centerY = ((cy - height * 0.5) / fy) * near;
  const halfH = ((height * 0.5) / fy) * near * scaleY;
  const bottom = centerY - halfH;
  const top = centerY + halfH;

  return out.makePerspective(left, right, top, bottom, near, far);
}

/**
 * Convert an OpenCV camera-to-world 4x4 row-major matrix (16 numbers) into a Three.js
 * world-space camera Matrix4 (column-major internal storage), optionally converting
 * from Z-up world coordinates to Three.js Y-up world coordinates.
 */
export function opencvCamToWorldToThreeMatrix(
  rowMajor4x4: ArrayLike<number>,
  worldUp: 'y' | 'z' = 'y',
  out = new THREE.Matrix4(),
): THREE.Matrix4 {
  const m = new THREE.Matrix4().set(
    rowMajor4x4[0], rowMajor4x4[1], rowMajor4x4[2], rowMajor4x4[3],
    rowMajor4x4[4], rowMajor4x4[5], rowMajor4x4[6], rowMajor4x4[7],
    rowMajor4x4[8], rowMajor4x4[9], rowMajor4x4[10], rowMajor4x4[11],
    rowMajor4x4[12], rowMajor4x4[13], rowMajor4x4[14], rowMajor4x4[15],
  );
  // T_three_c2w = (worldAlign) * T_opencv_c2w * OPENCV_TO_OPENGL_CAM
  out.copy(m).multiply(OPENCV_TO_OPENGL_CAM);
  if (worldUp === 'z') {
    out.premultiply(Z_UP_TO_Y_UP);
  }
  return out;
}

/**
 * Convert a rigid object/world 4x4 row-major matrix into a Three.js Matrix4,
 * optionally applying Z-up to Y-up world alignment.
 */
export function rigidRowMajorToThreeMatrix(
  rowMajor4x4: ArrayLike<number>,
  worldUp: 'y' | 'z' = 'y',
  out = new THREE.Matrix4(),
): THREE.Matrix4 {
  out.set(
    rowMajor4x4[0], rowMajor4x4[1], rowMajor4x4[2], rowMajor4x4[3],
    rowMajor4x4[4], rowMajor4x4[5], rowMajor4x4[6], rowMajor4x4[7],
    rowMajor4x4[8], rowMajor4x4[9], rowMajor4x4[10], rowMajor4x4[11],
    rowMajor4x4[12], rowMajor4x4[13], rowMajor4x4[14], rowMajor4x4[15],
  );
  if (worldUp === 'z') {
    // Similarity transform if mesh vertices are ALSO converted to Y-up,
    // or premultiply if mesh vertices stay in object-local frame.
    // Objects in Human2Sim store vertices in canonical object frame and T_obj2world in world frame,
    // so premultiplying by Z_UP_TO_Y_UP maps world output cleanly to Y-up!
    out.premultiply(Z_UP_TO_Y_UP);
  }
  return out;
}

/**
 * Project a 3D world point through a Three.js camera matrix (cam2world) and exact pinhole
 * projection matrix into image pixel coordinates [u, v, depthZ].
 */
export function projectWorldPointToPixel(
  worldPoint: THREE.Vector3,
  camToWorld: THREE.Matrix4,
  intrinsics: CameraIntrinsics,
): { u: number; v: number; depth: number; inFront: boolean } {
  const worldToCam = new THREE.Matrix4().copy(camToWorld).invert();
  const pCam = worldPoint.clone().applyMatrix4(worldToCam);
  // In Three.js camera space, in-front points have z < 0.
  const depth = -pCam.z;
  if (depth <= 1e-6) {
    return { u: NaN, v: NaN, depth, inFront: false };
  }
  const u = (pCam.x / depth) * intrinsics.fx + intrinsics.cx;
  const v = (-pCam.y / depth) * intrinsics.fy + intrinsics.cy;
  return { u, v, depth, inFront: true };
}

/**
 * Compute vertical FOV in degrees corresponding to pinhole (fy, height) for fallback displays.
 */
export function intrinsicsToVerticalFovDeg(intrinsics: CameraIntrinsics): number {
  return THREE.MathUtils.radToDeg(2 * Math.atan(intrinsics.height / (2 * intrinsics.fy)));
}
