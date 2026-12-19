import * as THREE from 'three';
import {
  TRACKING_STATUS,
  type CameraIntrinsics,
  type ContactBufferData,
  type DepthPointCloudBuffer,
  type EnvLightingConfig,
  type GaussianSplatData,
  type LoadedSceneDataset,
  type QualityMetricsSummary,
  type RolloutTrajectory,
  type TrajectoryBuffers,
} from '../types/dataset';
import { encodeSpzV2 } from './spzParser';

/**
 * Deterministic PRNG (mulberry32) so sample scenes are reproducible across runs.
 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Build an articulated 21-joint hand skeleton in world coordinates from wrist pose & grasp curl.
 * Joint layout follows MANO / MediaPipe convention:
 *  0: wrist
 *  1..4: thumb (CMC, MCP, IP, TIP)
 *  5..8: index (MCP, PIP, DIP, TIP)
 *  9..12: middle
 * 13..16: ring
 * 17..20: pinky
 */
export function buildArticulatedHandJoints(
  wristMatrix: THREE.Matrix4,
  side: 'left' | 'right',
  graspCurl: number,
  out: Float32Array,
  outOffset: number,
): void {
  const sign = side === 'right' ? 1 : -1;
  const fingerSpecs = [
    // Thumb
    { base: [sign * -0.028, -0.008, 0.022], dir: [sign * -0.45, -0.2, 0.85], lens: [0.026, 0.024, 0.020, 0.017], thumb: true },
    // Index
    { base: [sign * -0.024, 0.002, 0.072], dir: [sign * -0.08, 0.0, 1.0], lens: [0.001, 0.032, 0.022, 0.017], thumb: false },
    // Middle
    { base: [sign * -0.006, 0.004, 0.076], dir: [0.0, 0.0, 1.0], lens: [0.001, 0.035, 0.024, 0.018], thumb: false },
    // Ring
    { base: [sign * 0.012, 0.002, 0.073], dir: [sign * 0.06, 0.0, 1.0], lens: [0.001, 0.032, 0.022, 0.017], thumb: false },
    // Pinky
    { base: [sign * 0.028, -0.002, 0.066], dir: [sign * 0.14, 0.0, 1.0], lens: [0.001, 0.025, 0.018, 0.015], thumb: false },
  ];

  const v = new THREE.Vector3();
  // Joint 0: wrist origin
  v.set(0, 0, 0).applyMatrix4(wristMatrix);
  out[outOffset + 0] = v.x;
  out[outOffset + 1] = v.y;
  out[outOffset + 2] = v.z;

  let jIdx = 1;
  for (const f of fingerSpecs) {
    let px = f.base[0];
    let py = f.base[1];
    let pz = f.base[2];
    const dLen = Math.hypot(f.dir[0], f.dir[1], f.dir[2]) || 1;
    const dx = f.dir[0] / dLen;
    const dz = f.dir[2] / dLen;
    let pitch = 0;

    for (let seg = 0; seg < 4; seg++) {
      if (seg > 0) {
        const curlStep = f.thumb ? graspCurl * 0.36 : graspCurl * (0.48 + seg * 0.12);
        pitch += curlStep;
        const len = f.lens[seg];
        const horiz = Math.cos(pitch) * len;
        const vert = -Math.sin(pitch) * len;
        px += dx * horiz;
        py += vert;
        pz += dz * horiz;
      }
      v.set(px, py, pz).applyMatrix4(wristMatrix);
      out[outOffset + jIdx * 3 + 0] = v.x;
      out[outOffset + jIdx * 3 + 1] = v.y;
      out[outOffset + jIdx * 3 + 2] = v.z;
      jIdx++;
    }
  }
}

async function generateStaticStudioSplats(): Promise<GaussianSplatData> {
  const rand = mulberry32(42026);
  const tableCount = 4600;
  const matCount = 1400;
  const backWallCount = 1600;
  const propsCount = 900;
  const count = tableCount + matCount + backWallCount + propsCount;

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const colors = new Float32Array(count * 3);

  let idx = 0;
  const pushSplat = (
    x: number,
    y: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
    r: number,
    g: number,
    b: number,
    op: number,
  ) => {
    positions[idx * 3 + 0] = x;
    positions[idx * 3 + 1] = y;
    positions[idx * 3 + 2] = z;
    scales[idx * 3 + 0] = sx;
    scales[idx * 3 + 1] = sy;
    scales[idx * 3 + 2] = sz;
    rotations[idx * 4 + 0] = 0;
    rotations[idx * 4 + 1] = 0;
    rotations[idx * 4 + 2] = 0;
    rotations[idx * 4 + 3] = 1;
    colors[idx * 3 + 0] = Math.min(1, Math.max(0, r));
    colors[idx * 3 + 1] = Math.min(1, Math.max(0, g));
    colors[idx * 3 + 2] = Math.min(1, Math.max(0, b));
    opacities[idx] = op;
    idx++;
  };

  // Warm studio walnut tabletop at y = 0, x in [-0.75, 0.75], z in [-0.55, 0.55]
  for (let i = 0; i < tableCount; i++) {
    const x = (rand() - 0.5) * 1.5;
    const z = (rand() - 0.5) * 1.1;
    const y = -0.004 + (rand() - 0.5) * 0.004;
    const grain = Math.sin(x * 26 + Math.sin(z * 5) * 1.5) * 0.04 + (rand() - 0.5) * 0.03;
    const vignette = 1.0 - 0.22 * Math.min(1, Math.hypot(x * 0.9, z * 1.1));
    pushSplat(
      x,
      y,
      z,
      0.017 + rand() * 0.012,
      0.005,
      0.017 + rand() * 0.012,
      (0.32 + grain) * vignette,
      (0.24 + grain * 0.8) * vignette,
      (0.18 + grain * 0.6) * vignette,
      0.84 + rand() * 0.12,
    );
  }

  // Dark charcoal silicone workspace mat in center
  for (let i = 0; i < matCount; i++) {
    const x = (rand() - 0.5) * 0.72;
    const z = (rand() - 0.5) * 0.48;
    const y = 0.001 + (rand() - 0.5) * 0.002;
    const border = Math.abs(x) > 0.34 || Math.abs(z) > 0.225;
    const shade = border ? 0.28 : 0.14 + (rand() - 0.5) * 0.02;
    pushSplat(
      x,
      y,
      z,
      0.014 + rand() * 0.006,
      0.004,
      0.014 + rand() * 0.006,
      shade * 0.95,
      shade * 1.0,
      shade * 1.12,
      0.88,
    );
  }

  // Subtle matte studio rear wall
  for (let i = 0; i < backWallCount; i++) {
    const x = (rand() - 0.5) * 1.8;
    const y = 0.02 + rand() * 0.85;
    const z = -0.62 + (rand() - 0.5) * 0.03;
    const grad = 0.13 + (1 - y) * 0.06 + (rand() - 0.5) * 0.015;
    pushSplat(
      x,
      y,
      z,
      0.028 + rand() * 0.015,
      0.028 + rand() * 0.015,
      0.008,
      grad * 0.92,
      grad * 0.97,
      grad * 1.08,
      0.72,
    );
  }

  // Coaster target pad (left & right drop zone) + static ceramic tray
  for (let i = 0; i < propsCount; i++) {
    if (i < 450) {
      // Destination coaster at x = +0.21, z = -0.02
      const a = rand() * Math.PI * 2;
      const rad = Math.sqrt(rand()) * 0.075;
      const x = 0.21 + Math.cos(a) * rad;
      const z = -0.02 + Math.sin(a) * rad;
      const ring = rad > 0.064;
      pushSplat(
        x,
        0.005,
        z,
        0.009,
        0.004,
        0.009,
        ring ? 0.22 : 0.45,
        ring ? 0.65 : 0.38,
        ring ? 0.85 : 0.30,
        0.92,
      );
    } else {
      // Small reference calibration block at back-left (-0.36, 0.03, -0.24)
      const x = -0.36 + (rand() - 0.5) * 0.09;
      const y = 0.005 + rand() * 0.06;
      const z = -0.24 + (rand() - 0.5) * 0.09;
      const checker = ((Math.floor((x + 1) * 40) + Math.floor((z + 1) * 40)) & 1) === 0;
      const c = checker ? 0.82 : 0.16;
      pushSplat(x, y, z, 0.008, 0.008, 0.008, c, c * 0.98, c * 0.95, 0.92);
    }
  }

  const rawBytes = await encodeSpzV2(
    { count, positions, scales, rotations, opacities, colors, shDegree: 0 },
    12,
    true,
  );

  return {
    count,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    shDegree: 0,
    rawBytes,
    fileName: 'static_gaussians.spz',
  };
}

async function generateObjectMugSplats(): Promise<GaussianSplatData> {
  const rand = mulberry32(99102);
  const bodyCount = 1200;
  const handleCount = 360;
  const count = bodyCount + handleCount;

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const colors = new Float32Array(count * 3);

  const radius = 0.043;
  const height = 0.105;

  let idx = 0;
  for (let i = 0; i < bodyCount; i++) {
    const theta = rand() * Math.PI * 2;
    const h = rand() * height;
    const r = radius + (rand() - 0.5) * 0.003;
    const isRim = h > height - 0.012;
    positions[idx * 3 + 0] = Math.cos(theta) * r;
    positions[idx * 3 + 1] = h;
    positions[idx * 3 + 2] = Math.sin(theta) * r;
    scales[idx * 3 + 0] = 0.0065;
    scales[idx * 3 + 1] = 0.0065;
    scales[idx * 3 + 2] = 0.0065;
    rotations[idx * 4 + 3] = 1;
    opacities[idx] = 0.95;
    colors[idx * 3 + 0] = isRim ? 0.91 : 0.84 + (rand() - 0.5) * 0.04;
    colors[idx * 3 + 1] = isRim ? 0.89 : 0.36 + (rand() - 0.5) * 0.03;
    colors[idx * 3 + 2] = isRim ? 0.85 : 0.24 + (rand() - 0.5) * 0.03;
    idx++;
  }

  for (let i = 0; i < handleCount; i++) {
    const phi = -Math.PI * 0.45 + rand() * Math.PI * 0.9;
    const x = radius + Math.cos(phi) * 0.028;
    const y = height * 0.52 + Math.sin(phi) * 0.033;
    const z = (rand() - 0.5) * 0.01;
    positions[idx * 3 + 0] = x;
    positions[idx * 3 + 1] = y;
    positions[idx * 3 + 2] = z;
    scales[idx * 3 + 0] = 0.0055;
    scales[idx * 3 + 1] = 0.0055;
    scales[idx * 3 + 2] = 0.0055;
    rotations[idx * 4 + 3] = 1;
    opacities[idx] = 0.94;
    colors[idx * 3 + 0] = 0.86;
    colors[idx * 3 + 1] = 0.38;
    colors[idx * 3 + 2] = 0.25;
    idx++;
  }

  const rawBytes = await encodeSpzV2(
    { count, positions, scales, rotations, opacities, colors, shDegree: 0 },
    12,
    true,
  );

  return {
    count,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    shDegree: 0,
    rawBytes,
    fileName: 'object_mug.spz',
  };
}

/**
 * Generates a realistic, fully interactive Human2Sim Studio sample scene (pick & place mug)
 * with zero external network dependencies.
 */
export async function buildProceduralSampleScene(): Promise<LoadedSceneDataset> {
  const numFrames = 180;
  const fps = 30;

  const intrinsics: CameraIntrinsics = {
    fx: 720,
    fy: 720,
    cx: 640,
    cy: 360,
    width: 1280,
    height: 720,
    near: 0.03,
    far: 40,
  };

  const lighting: EnvLightingConfig = {
    dominantLight: {
      direction: [1.6, 2.8, 1.4],
      color: [1.0, 0.97, 0.92],
      intensity: 2.8,
      castShadow: true,
    },
    ambient: {
      skyColor: [0.68, 0.76, 0.92],
      groundColor: [0.22, 0.18, 0.15],
      intensity: 0.72,
    },
    exposure: 1.08,
    iblPreset: 'studio',
  };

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

  const rolloutMatrices = new Float32Array(numFrames * 16);
  const rolloutValid = new Uint8Array(numFrames);
  const rolloutRewards = new Float32Array(numFrames);

  const graspMask = new Uint8Array(numFrames);
  const penetrationMmPerFrame = new Float32Array(numFrames);
  const contactGapMmPerFrame = new Float32Array(numFrames);
  const contactPosList: number[] = [];
  const contactNormList: number[] = [];
  const contactSdfList: number[] = [];
  const contactSideList: number[] = [];
  const contactFrameIndex: Array<{ offset: number; count: number }> = [];

  // Depth point cloud samples (160 pts/frame for fast zero-alloc visualization)
  const maxDepthPts = 160;
  const depthPositions = new Float32Array(numFrames * maxDepthPts * 3);
  const depthColors = new Float32Array(numFrames * maxDepthPts * 3);
  const depthCounts = new Uint32Array(numFrames);

  const camPos = new THREE.Vector3();
  const camTarget = new THREE.Vector3();
  const upVec = new THREE.Vector3(0, 1, 0);
  const tmpMat = new THREE.Matrix4();
  const objPos = new THREE.Vector3();
  const objQuat = new THREE.Quaternion();
  const objScale = new THREE.Vector3(1, 1, 1);
  const euler = new THREE.Euler();
  const rightWristPos = new THREE.Vector3();
  const rightWristQuat = new THREE.Quaternion();
  const leftWristPos = new THREE.Vector3();
  const leftWristQuat = new THREE.Quaternion();
  const rand = mulberry32(7711);

  const smoothstep = (e0: number, e1: number, x: number) => {
    const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  for (let f = 0; f < numFrames; f++) {
    const t = f / (numFrames - 1);

    // 1. Subtle natural ego-camera head motion looking down at tabletop
    camPos.set(
      -0.06 + Math.sin(t * Math.PI * 1.6) * 0.08,
      0.56 + Math.sin(t * Math.PI * 2.0) * 0.025,
      0.52 - Math.cos(t * Math.PI) * 0.04,
    );
    camTarget.set(
      -0.02 + smoothstep(0.28, 0.78, t) * 0.14,
      0.06 + Math.sin(t * Math.PI) * 0.04,
      -0.02,
    );
    tmpMat.lookAt(camPos, camTarget, upVec);
    tmpMat.setPosition(camPos);
    cameraMatrices.set(tmpMat.elements, f * 16);
    cameraValid[f] = 1;

    // 2. Mug pick-and-place trajectory: rest at (-0.19, 0, 0.02) -> lift -> place at (+0.21, 0, -0.02)
    const carryPhase = smoothstep(0.24, 0.74, t);
    const liftArc = Math.sin(carryPhase * Math.PI);
    const ox = THREE.MathUtils.lerp(-0.19, 0.21, carryPhase);
    const oy = liftArc * 0.155;
    const oz = THREE.MathUtils.lerp(0.02, -0.02, carryPhase) + Math.sin(carryPhase * Math.PI) * 0.05;
    const yaw = carryPhase * 0.85;
    const tilt = Math.sin(carryPhase * Math.PI) * 0.18;

    objPos.set(ox, oy, oz);
    euler.set(tilt * 0.4, yaw, -tilt);
    objQuat.setFromEuler(euler);
    tmpMat.compose(objPos, objQuat, objScale);
    objectMatrices.set(tmpMat.elements, f * 16);

    // Rollout trajectory (slightly smoother physics simulation with 1.4cm drift during mid-air carry)
    const simPos = objPos.clone().add(
      new THREE.Vector3(
        Math.sin(carryPhase * Math.PI) * 0.016,
        Math.sin(carryPhase * Math.PI) * 0.012,
        Math.sin(carryPhase * Math.PI * 2) * 0.011,
      ),
    );
    const simQuat = objQuat.clone();
    tmpMat.compose(simPos, simQuat, objScale);
    rolloutMatrices.set(tmpMat.elements, f * 16);
    rolloutValid[f] = 1;
    rolloutRewards[f] = 0.72 + 0.26 * (1 - Math.abs(Math.sin(carryPhase * Math.PI)) * 0.35);

    // 3. Tracking status bands + reprojection error
    let status: number = TRACKING_STATUS.OBSERVED;
    let reproj = 1.4 + Math.sin(f * 0.23) * 0.45 + rand() * 0.35;
    if (f >= 48 && f < 66) {
      status = TRACKING_STATUS.PROPAGATED_HAND;
      reproj = 3.2 + Math.sin(f * 0.4) * 0.8;
    } else if (f >= 66 && f < 74) {
      status = TRACKING_STATUS.PROPAGATED_HOLD;
      reproj = 4.6 + rand() * 0.9;
    } else if (f >= 74 && f < 82) {
      status = TRACKING_STATUS.REACQUIRED;
      reproj = 2.1 + rand() * 0.5;
    } else if (f >= 116 && f < 126) {
      status = TRACKING_STATUS.INTERPOLATED;
      reproj = 3.8 + rand() * 0.6;
    } else if (f >= 126 && f < 130) {
      status = TRACKING_STATUS.MISSING;
      reproj = 6.2;
    } else if (f >= 130 && f < 138) {
      status = TRACKING_STATUS.REACQUIRED;
      reproj = 1.9 + rand() * 0.4;
    }
    objectStatus[f] = status;
    reprojectionErrorPx[f] = reproj;

    // 4. Right hand reaches, grasps (frames 36..138), and releases
    const reachIn = smoothstep(0.02, 0.21, t);
    const releaseOut = smoothstep(0.77, 0.95, t);
    const graspCurl = Math.min(1, smoothstep(0.18, 0.25, t) * (1 - smoothstep(0.73, 0.81, t)));

    const restRight = new THREE.Vector3(0.32, 0.14, 0.28);
    const graspOffset = new THREE.Vector3(0.105, 0.068, 0.055);
    const targetRight = objPos.clone().add(graspOffset);
    const rightBlend = reachIn * (1 - releaseOut);
    rightWristPos.lerpVectors(restRight, targetRight, rightBlend);
    rightWristQuat.setFromEuler(
      new THREE.Euler(-0.35, -Math.PI * 0.62 + carryPhase * 0.45, 0.35 * graspCurl),
    );
    tmpMat.compose(rightWristPos, rightWristQuat, objScale);
    rightHandWristMatrices.set(tmpMat.elements, f * 16);
    rightHandValid[f] = 1;
    buildArticulatedHandJoints(tmpMat, 'right', graspCurl, rightHandJoints, f * 63);

    // 5. Left hand hovers near workspace mat to steady then recedes
    const leftEngage = Math.sin(smoothstep(0.1, 0.88, t) * Math.PI);
    leftWristPos.set(-0.27 + leftEngage * 0.06, 0.075 + leftEngage * 0.035, 0.19 - leftEngage * 0.08);
    leftWristQuat.setFromEuler(new THREE.Euler(-0.22, Math.PI * 0.72, -0.15));
    tmpMat.compose(leftWristPos, leftWristQuat, objScale);
    leftHandWristMatrices.set(tmpMat.elements, f * 16);
    leftHandValid[f] = 1;
    buildArticulatedHandJoints(tmpMat, 'left', 0.22 + leftEngage * 0.25, leftHandJoints, f * 63);

    // 6. Contact points & penetration/gap diagnostics
    const inGrasp = graspCurl > 0.55;
    graspMask[f] = inGrasp ? 1 : 0;
    const cStart = contactPosList.length / 3;
    if (inGrasp) {
      const nContacts = 4;
      let maxPen = 0;
      let sumGap = 0;
      for (let c = 0; c < nContacts; c++) {
        const ang = (c / nContacts) * Math.PI * 1.4 - 0.5;
        const cx = objPos.x + Math.cos(ang) * 0.044;
        const cy = objPos.y + 0.036 + c * 0.015;
        const cz = objPos.z + Math.sin(ang) * 0.044;
        contactPosList.push(cx, cy, cz);
        contactNormList.push(Math.cos(ang), 0.1, Math.sin(ang));
        // Slight penetration peak around frame 62 and frame 108
        const penPulse =
          Math.exp(-Math.pow((f - 62) / 6, 2)) * 3.8 +
          Math.exp(-Math.pow((f - 108) / 5, 2)) * 2.6;
        const sdf = c === 1 ? -penPulse - 0.3 : 0.8 + rand() * 1.4;
        contactSdfList.push(sdf);
        contactSideList.push(1);
        if (sdf < 0) maxPen = Math.max(maxPen, -sdf);
        sumGap += Math.abs(sdf);
      }
      penetrationMmPerFrame[f] = maxPen;
      contactGapMmPerFrame[f] = sumGap / nContacts;
      contactFrameIndex.push({ offset: cStart, count: nContacts });
    } else {
      penetrationMmPerFrame[f] = 0;
      contactGapMmPerFrame[f] = 14.0 * (1 - graspCurl);
      contactFrameIndex.push({ offset: cStart, count: 0 });
    }

    // 7. Depth point cloud samples around mug & tabletop
    depthCounts[f] = maxDepthPts;
    const dBase = f * maxDepthPts * 3;
    for (let p = 0; p < maxDepthPts; p++) {
      if (p < 70) {
        const a = (p / 70) * Math.PI * 2;
        const h = ((p * 17) % 100) / 100 * 0.105;
        depthPositions[dBase + p * 3 + 0] = objPos.x + Math.cos(a) * 0.045;
        depthPositions[dBase + p * 3 + 1] = objPos.y + h;
        depthPositions[dBase + p * 3 + 2] = objPos.z + Math.sin(a) * 0.045;
        depthColors[dBase + p * 3 + 0] = 0.22;
        depthColors[dBase + p * 3 + 1] = 0.78;
        depthColors[dBase + p * 3 + 2] = 0.96;
      } else {
        const gx = ((p - 70) % 10 - 4.5) * 0.07;
        const gz = (Math.floor((p - 70) / 10) - 4.0) * 0.06;
        depthPositions[dBase + p * 3 + 0] = gx;
        depthPositions[dBase + p * 3 + 1] = 0.004;
        depthPositions[dBase + p * 3 + 2] = gz;
        depthColors[dBase + p * 3 + 0] = 0.42;
        depthColors[dBase + p * 3 + 1] = 0.52;
        depthColors[dBase + p * 3 + 2] = 0.64;
      }
    }

    // 8. Projected 2D normalized object centroid for Compare Video Overlay
    projectedObject2D[f * 3 + 0] = 0.5 + ox * 0.9;
    projectedObject2D[f * 3 + 1] = 0.58 - oy * 1.4;
    projectedObject2D[f * 3 + 2] = 0.07;
  }

  const contacts: ContactBufferData = {
    frameIndex: contactFrameIndex,
    positions: new Float32Array(contactPosList),
    normals: new Float32Array(contactNormList),
    signedDistanceMm: new Float32Array(contactSdfList),
    handSide: new Uint8Array(contactSideList),
    graspMask,
    penetrationMmPerFrame,
    contactGapMmPerFrame,
  };

  const depthPoints: DepthPointCloudBuffer = {
    maxPointsPerFrame: maxDepthPts,
    positions: depthPositions,
    colors: depthColors,
    counts: depthCounts,
  };

  const rollouts: RolloutTrajectory[] = [
    {
      id: 'isaac-sim-v1',
      name: 'Isaac Sim Rollout #01',
      objectMatrices: rolloutMatrices,
      valid: rolloutValid,
      rewards: rolloutRewards,
    },
  ];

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
    depthPoints,
  };

  const [staticSplats, objectSplats] = await Promise.all([
    generateStaticStudioSplats(),
    generateObjectMugSplats(),
  ]);

  const quality: QualityMetricsSummary = {
    reprojectionErrorMeanPx: 2.14,
    reprojectionErrorP95Px: 4.82,
    contactGapMeanMm: 1.42,
    maxPenetrationMm: 4.10,
    observedRatio: 0.78,
    handAssistedRatio: 0.14,
    missingFrames: 4,
    psnrDb: 31.4,
    gravityAligned: true,
  };

  return {
    id: 'sample-tabletop-mug',
    name: 'Tabletop Mug Pick-and-Place (Studio Sample)',
    sourceKind: 'procedural-sample',
    worldUp: 'y',
    intrinsics,
    lighting,
    quality,
    trajectories,
    staticSplats,
    objectSplats,
    proceduralPreset: 'tabletop-mug',
    blobUrls: [],
  };
}
