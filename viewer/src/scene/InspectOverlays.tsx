import React, { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { studioPlayback } from '../engine/PlaybackController';
import { useUIStore } from '../state/uiStore';
import {
  TRACKING_STATUS_COLORS,
  TRACKING_STATUS_NAMES,
  type LoadedSceneDataset,
} from '../types/dataset';

interface InspectOverlaysProps {
  dataset: LoadedSceneDataset;
}

const MAX_CONTACT_INSTANCES = 128;

/**
 * Zero-allocation Inspect diagnostic overlays:
 * - InstancedMesh contact target spheres + penetration/gap color coding + normal shafts
 * - Color-coded 3D object trajectory ribbon colored by TrackingStatus enum
 * - Camera trajectory line + live moving camera frustum wireframe
 * - Pre-allocated depth point cloud (`setDrawRange`, zero per-frame GPU VBO creation)
 */
export function InspectOverlays({ dataset }: InspectOverlaysProps) {
  const layers = useUIStore((s) => s.layers);

  const contactSpheresRef = useRef<THREE.InstancedMesh>(null);
  const contactNormalsRef = useRef<THREE.InstancedMesh>(null);
  const activeFrustumRef = useRef<THREE.Group>(null);
  const depthPointsRef = useRef<THREE.Points>(null);

  // Scratch math (zero GC)
  const dummyMat = useRef(new THREE.Matrix4());
  const pos = useRef(new THREE.Vector3());
  const nrm = useRef(new THREE.Vector3());
  const quat = useRef(new THREE.Quaternion());
  const scl = useRef(new THREE.Vector3());
  const upY = useRef(new THREE.Vector3(0, 1, 0));
  const color = useRef(new THREE.Color());
  const camMat = useRef(new THREE.Matrix4());
  const lastDepthFrame = useRef(-1);

  const { sphereGeo, normalGeo, contactMat, normalMat } = useMemo(() => {
    const sg = new THREE.SphereGeometry(0.0055, 10, 8);
    const ng = new THREE.CylinderGeometry(0.0012, 0.0018, 0.028, 6);
    ng.translate(0, 0.014, 0);
    const cm = new THREE.MeshStandardMaterial({
      color: '#FFFFFF',
      roughness: 0.35,
      metalness: 0.1,
    });
    const nm = new THREE.MeshBasicMaterial({ color: '#FACC15' });
    return { sphereGeo: sg, normalGeo: ng, contactMat: cm, normalMat: nm };
  }, []);

  // Build static object trajectory ribbon geometry colored by TrackingStatus
  const trajGeometry = useMemo(() => {
    const { numFrames, objectMatrices, objectStatus } = dataset.trajectories;
    const positions = new Float32Array(Math.max(2, numFrames) * 3);
    const colors = new Float32Array(Math.max(2, numFrames) * 3);
    const c = new THREE.Color();
    for (let i = 0; i < numFrames; i++) {
      const mOff = i * 16;
      positions[i * 3] = objectMatrices[mOff + 12];
      positions[i * 3 + 1] = objectMatrices[mOff + 13];
      positions[i * 3 + 2] = objectMatrices[mOff + 14];
      const statusName = TRACKING_STATUS_NAMES[objectStatus[i]] ?? 'MISSING';
      c.set(TRACKING_STATUS_COLORS[statusName]);
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return geo;
  }, [dataset.trajectories]);

  // Camera path line + frustum unit geometry
  const { camPathGeo, frustumGeo } = useMemo(() => {
    const { numFrames, cameraMatrices } = dataset.trajectories;
    const pts = new Float32Array(Math.max(2, numFrames) * 3);
    for (let i = 0; i < numFrames; i++) {
      const mOff = i * 16;
      pts[i * 3] = cameraMatrices[mOff + 12];
      pts[i * 3 + 1] = cameraMatrices[mOff + 13];
      pts[i * 3 + 2] = cameraMatrices[mOff + 14];
    }
    const pathGeo = new THREE.BufferGeometry();
    pathGeo.setAttribute('position', new THREE.BufferAttribute(pts, 3));

    const { fx, fy, cx, cy, width, height } = dataset.intrinsics;
    const d = 0.14;
    const corners: [number, number, number][] = [
      [((0 - cx) / fx) * d, -((0 - cy) / fy) * d, -d],
      [((width - cx) / fx) * d, -((0 - cy) / fy) * d, -d],
      [((width - cx) / fx) * d, -((height - cy) / fy) * d, -d],
      [((0 - cx) / fx) * d, -((height - cy) / fy) * d, -d],
    ];
    const segs = [
      0, 0, 0, ...corners[0],
      0, 0, 0, ...corners[1],
      0, 0, 0, ...corners[2],
      0, 0, 0, ...corners[3],
      ...corners[0], ...corners[1],
      ...corners[1], ...corners[2],
      ...corners[2], ...corners[3],
      ...corners[3], ...corners[0],
    ];
    const fGeo = new THREE.BufferGeometry();
    fGeo.setAttribute('position', new THREE.Float32BufferAttribute(segs, 3));
    return { camPathGeo: pathGeo, frustumGeo: fGeo };
  }, [dataset.trajectories, dataset.intrinsics]);

  // Pre-allocated zero-churn depth point cloud BufferGeometry
  const depthGeo = useMemo(() => {
    const maxPts = dataset.trajectories.depthPoints?.maxPointsPerFrame ?? 2048;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxPts * 3), 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(maxPts * 3), 3));
    geo.setDrawRange(0, 0);
    return geo;
  }, [dataset.trajectories.depthPoints]);

  useEffect(() => {
    return () => {
      sphereGeo.dispose();
      normalGeo.dispose();
      contactMat.dispose();
      normalMat.dispose();
      trajGeometry.dispose();
      camPathGeo.dispose();
      frustumGeo.dispose();
      depthGeo.dispose();
    };
  }, [sphereGeo, normalGeo, contactMat, normalMat, trajGeometry, camPathGeo, frustumGeo, depthGeo]);

  useFrame(() => {
    const frame = studioPlayback.currentFrame;

    // 1. Update contact target spheres & normal vectors
    if (layers.contacts && contactSpheresRef.current && contactNormalsRef.current) {
      const cBuf = dataset.trajectories.contacts;
      const entry = cBuf.frameIndex[frame];
      const count = entry ? Math.min(MAX_CONTACT_INSTANCES, entry.count) : 0;
      const spheres = contactSpheresRef.current;
      const normals = contactNormalsRef.current;
      spheres.count = count;
      normals.count = count;

      for (let i = 0; i < count; i++) {
        const idx = entry.offset + i;
        pos.current.set(
          cBuf.positions[idx * 3],
          cBuf.positions[idx * 3 + 1],
          cBuf.positions[idx * 3 + 2],
        );
        nrm.current
          .set(cBuf.normals[idx * 3], cBuf.normals[idx * 3 + 1], cBuf.normals[idx * 3 + 2])
          .normalize();
        const sd = cBuf.signedDistanceMm[idx] ?? 0;

        // Red for penetration (< -1mm), emerald for clean contact, amber for gap
        if (sd < -1.0) color.current.set('#EF4444');
        else if (sd <= 3.0) color.current.set('#10B981');
        else color.current.set('#F59E0B');

        dummyMat.current.makeTranslation(pos.current.x, pos.current.y, pos.current.z);
        spheres.setMatrixAt(i, dummyMat.current);
        spheres.setColorAt(i, color.current);

        quat.current.setFromUnitVectors(upY.current, nrm.current);
        scl.current.set(1, 1, 1);
        dummyMat.current.compose(pos.current, quat.current, scl.current);
        normals.setMatrixAt(i, dummyMat.current);
      }
      spheres.instanceMatrix.needsUpdate = true;
      if (spheres.instanceColor) spheres.instanceColor.needsUpdate = true;
      normals.instanceMatrix.needsUpdate = true;
    }

    // 2. Update active camera frustum pose
    if (layers.cameraFrustum && activeFrustumRef.current) {
      const ok = studioPlayback.sampleCameraMatrix(camMat.current);
      activeFrustumRef.current.visible = ok;
      if (ok) {
        activeFrustumRef.current.matrix.copy(camMat.current);
        activeFrustumRef.current.matrixAutoUpdate = false;
        activeFrustumRef.current.matrixWorldNeedsUpdate = true;
      }
    }

    // 3. Update pre-allocated depth point cloud (only when frame index changes)
    if (layers.depthPointCloud && depthPointsRef.current && dataset.trajectories.depthPoints) {
      if (lastDepthFrame.current !== frame) {
        lastDepthFrame.current = frame;
        const dp = dataset.trajectories.depthPoints;
        const count = dp.counts[frame] ?? 0;
        const srcOff = frame * dp.maxPointsPerFrame * 3;
        const posAttr = depthGeo.getAttribute('position') as THREE.BufferAttribute;
        const colAttr = depthGeo.getAttribute('color') as THREE.BufferAttribute;
        (posAttr.array as Float32Array).set(
          dp.positions.subarray(srcOff, srcOff + count * 3),
          0,
        );
        (colAttr.array as Float32Array).set(
          dp.colors.subarray(srcOff, srcOff + count * 3),
          0,
        );
        posAttr.needsUpdate = true;
        colAttr.needsUpdate = true;
        depthGeo.setDrawRange(0, count);
      }
    }
  });

  return (
    <group name="inspect-overlays">
      {layers.contacts && (
        <group name="contact-visuals">
          <instancedMesh
            ref={contactSpheresRef}
            args={[sphereGeo, contactMat, MAX_CONTACT_INSTANCES]}
            frustumCulled={false}
          />
          <instancedMesh
            ref={contactNormalsRef}
            args={[normalGeo, normalMat, MAX_CONTACT_INSTANCES]}
            frustumCulled={false}
          />
        </group>
      )}

      {layers.trajectories && (
        <line name="object-trajectory-ribbon">
          <primitive object={trajGeometry} attach="geometry" />
          <lineBasicMaterial vertexColors transparent opacity={0.9} />
        </line>
      )}

      {layers.cameraFrustum && (
        <group name="camera-frustum-rig">
          <line name="camera-path">
            <primitive object={camPathGeo} attach="geometry" />
            <lineBasicMaterial color="#94A3B8" transparent opacity={0.45} />
          </line>
          <group ref={activeFrustumRef} name="active-camera-frustum">
            <lineSegments geometry={frustumGeo}>
              <lineBasicMaterial color="#F8FAFC" transparent opacity={0.92} />
            </lineSegments>
          </group>
        </group>
      )}

      {layers.depthPointCloud && dataset.trajectories.depthPoints && (
        <points ref={depthPointsRef} geometry={depthGeo} frustumCulled={false}>
          <pointsMaterial size={0.008} vertexColors transparent opacity={0.72} sizeAttenuation />
        </points>
      )}
    </group>
  );
}
