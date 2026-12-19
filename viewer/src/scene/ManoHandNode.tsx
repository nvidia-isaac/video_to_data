import React, { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { studioPlayback } from '../engine/PlaybackController';
import { useUIStore } from '../state/uiStore';
import type { HandShadingMode } from '../types/dataset';

/**
 * 20 anatomical bone connections across the 21-joint MANO / MediaPipe hand graph.
 */
const HAND_BONES: ReadonlyArray<readonly [number, number, number]> = [
  // [parent, child, radius] — anatomical slim human hand proportions (meters)
  [0, 1, 0.0090], [1, 2, 0.0076], [2, 3, 0.0066], [3, 4, 0.0058], // Thumb
  [0, 5, 0.0095], [5, 6, 0.0068], [6, 7, 0.0059], [7, 8, 0.0050], // Index
  [0, 9, 0.0098], [9, 10, 0.0070], [10, 11, 0.0060], [11, 12, 0.0052], // Middle
  [0, 13, 0.0092], [13, 14, 0.0065], [14, 15, 0.0056], [15, 16, 0.0049], // Ring
  [0, 17, 0.0084], [17, 18, 0.0058], [18, 19, 0.0050], [19, 20, 0.0044], // Pinky
  // Palm metacarpal bridges
  [5, 9, 0.0086], [9, 13, 0.0086], [13, 17, 0.0080], [1, 5, 0.0084],
];

const JOINT_RADII = [
  0.0135, // wrist (compact, no protruding ball)
  0.0092, 0.0078, 0.0068, 0.0058, // thumb
  0.0078, 0.0068, 0.0058, 0.0050, // index
  0.0080, 0.0070, 0.0060, 0.0052, // middle
  0.0075, 0.0065, 0.0056, 0.0049, // ring
  0.0068, 0.0058, 0.0050, 0.0044, // pinky
];

interface SingleHandProps {
  side: 'left' | 'right';
  shading: HandShadingMode;
  visible: boolean;
}

function SingleArticulatedHand({ side, shading, visible }: SingleHandProps) {
  const jointsRef = useRef<THREE.InstancedMesh>(null);
  const bonesRef = useRef<THREE.InstancedMesh>(null);
  const palmRef = useRef<THREE.Mesh>(null);

  // Pre-allocated scratch buffers (zero GC per frame)
  const jointsBuf = useRef(new Float32Array(21 * 3));
  const wristMat = useRef(new THREE.Matrix4());
  const pA = useRef(new THREE.Vector3());
  const pB = useRef(new THREE.Vector3());
  const mid = useRef(new THREE.Vector3());
  const dir = useRef(new THREE.Vector3());
  const quat = useRef(new THREE.Quaternion());
  const scale = useRef(new THREE.Vector3());
  const mat = useRef(new THREE.Matrix4());
  const upY = useRef(new THREE.Vector3(0, 1, 0));
  const palmCenter = useRef(new THREE.Vector3());
  const tmpColor = useRef(new THREE.Color());

  const { sphereGeo, boneGeo, palmGeo } = useMemo(() => {
    const s = new THREE.SphereGeometry(1, 14, 12);
    const b = new THREE.CylinderGeometry(0.92, 1.04, 1, 12);
    const p = new THREE.SphereGeometry(1, 16, 12);
    return { sphereGeo: s, boneGeo: b, palmGeo: p };
  }, []);

  const material = useMemo(() => {
    if (shading === 'skin') {
      // Natural warm physical skin shading for Replay mode
      return new THREE.MeshPhysicalMaterial({
        color: side === 'right' ? '#E4B89E' : '#DEB096',
        roughness: 0.62,
        metalness: 0.0,
        sheen: 0.25,
        sheenRoughness: 0.72,
        sheenColor: new THREE.Color('#F7D6C2'),
        clearcoat: 0.03,
        clearcoatRoughness: 0.7,
      });
    }
    if (shading === 'translucent') {
      return new THREE.MeshPhysicalMaterial({
        color: side === 'right' ? '#38BDF8' : '#A78BFA',
        roughness: 0.3,
        metalness: 0.05,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      });
    }
    if (shading === 'wireframe') {
      return new THREE.MeshBasicMaterial({
        color: side === 'right' ? '#38BDF8' : '#A78BFA',
        wireframe: true,
        transparent: true,
        opacity: 0.78,
      });
    }
    // Heatmap mode (uses instance colors for contact proximity)
    return new THREE.MeshStandardMaterial({
      color: '#FFFFFF',
      roughness: 0.45,
      metalness: 0.05,
    });
  }, [shading, side]);

  useEffect(() => {
    return () => {
      sphereGeo.dispose();
      boneGeo.dispose();
      palmGeo.dispose();
    };
  }, [sphereGeo, boneGeo, palmGeo]);

  useEffect(() => {
    return () => {
      material.dispose();
    };
  }, [material]);

  useFrame(() => {
    const jMesh = jointsRef.current;
    const bMesh = bonesRef.current;
    const pMesh = palmRef.current;
    if (!jMesh || !bMesh || !pMesh) return;

    const hasJoints = visible && studioPlayback.sampleHandJoints(side, jointsBuf.current);
    const hasWrist = visible && studioPlayback.sampleHandWristMatrix(side, wristMat.current);
    const active = hasJoints && hasWrist;

    jMesh.visible = active;
    bMesh.visible = active;
    pMesh.visible = active;
    if (!active) return;

    const jb = jointsBuf.current;
    const diag = shading === 'heatmap' ? studioPlayback.getDiagnosticsAt() : null;
    const heatFactor = diag && diag.activeContacts > 0 ? Math.min(1, 0.35 + diag.penetrationMm / 5) : 0;

    // 1. Update 21 joint instances
    for (let i = 0; i < 21; i++) {
      const r = JOINT_RADII[i];
      pA.current.set(jb[i * 3], jb[i * 3 + 1], jb[i * 3 + 2]);
      quat.current.identity();
      scale.current.set(r, r, r);
      mat.current.compose(pA.current, quat.current, scale.current);
      jMesh.setMatrixAt(i, mat.current);

      if (shading === 'heatmap') {
        const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
        if (isTip && side === 'right' && heatFactor > 0) {
          tmpColor.current.setRGB(0.95, 0.25 + (1 - heatFactor) * 0.55, 0.18);
        } else {
          tmpColor.current.setRGB(0.22, 0.55, 0.85);
        }
        jMesh.setColorAt(i, tmpColor.current);
      }
    }
    jMesh.instanceMatrix.needsUpdate = true;
    if (jMesh.instanceColor) jMesh.instanceColor.needsUpdate = true;

    // 2. Update 24 bone capsule segments
    for (let i = 0; i < HAND_BONES.length; i++) {
      const [a, b, rad] = HAND_BONES[i];
      pA.current.set(jb[a * 3], jb[a * 3 + 1], jb[a * 3 + 2]);
      pB.current.set(jb[b * 3], jb[b * 3 + 1], jb[b * 3 + 2]);
      mid.current.addVectors(pA.current, pB.current).multiplyScalar(0.5);
      dir.current.subVectors(pB.current, pA.current);
      const len = dir.current.length();
      if (len < 1e-5) {
        scale.current.set(0, 0, 0);
        mat.current.compose(mid.current, quat.current, scale.current);
      } else {
        dir.current.multiplyScalar(1 / len);
        quat.current.setFromUnitVectors(upY.current, dir.current);
        scale.current.set(rad, len, rad);
        mat.current.compose(mid.current, quat.current, scale.current);
      }
      bMesh.setMatrixAt(i, mat.current);

      if (shading === 'heatmap') {
        tmpColor.current.setRGB(0.24, 0.48, 0.78);
        bMesh.setColorAt(i, tmpColor.current);
      }
    }
    bMesh.instanceMatrix.needsUpdate = true;
    if (bMesh.instanceColor) bMesh.instanceColor.needsUpdate = true;

    // 3. Palm core ellipsoid centered between wrist (0) and middle MCP (9)
    pA.current.set(jb[0], jb[1], jb[2]);
    pB.current.set(jb[9 * 3], jb[9 * 3 + 1], jb[9 * 3 + 2]);
    palmCenter.current.lerpVectors(pA.current, pB.current, 0.52);
    wristMat.current.decompose(pA.current, quat.current, scale.current);
    pMesh.position.copy(palmCenter.current);
    pMesh.quaternion.copy(quat.current);
    pMesh.scale.set(0.030, 0.011, 0.036);
  });

  const castShadow = shading === 'skin';

  return (
    <group name={`mano-hand-${side}`}>
      <instancedMesh
        ref={jointsRef}
        args={[sphereGeo, material, 21]}
        castShadow={castShadow}
        receiveShadow={castShadow}
        frustumCulled={false}
      />
      <instancedMesh
        ref={bonesRef}
        args={[boneGeo, material, HAND_BONES.length]}
        castShadow={castShadow}
        receiveShadow={castShadow}
        frustumCulled={false}
      />
      <mesh
        ref={palmRef}
        geometry={palmGeo}
        material={material}
        castShadow={castShadow}
        receiveShadow={castShadow}
      />
    </group>
  );
}

/**
 * Dual articulated MANO-style hands.
 * Switches seamlessly between opaque realistic skin (Replay) and translucent/wireframe/heatmap (Inspect).
 */
export function ManoHandNode() {
  const visible = useUIStore((s) => s.layers.hands);
  const handShading = useUIStore((s) => s.handShading);

  return (
    <group name="dual-hands-root">
      <SingleArticulatedHand side="left" shading={handShading} visible={visible} />
      <SingleArticulatedHand side="right" shading={handShading} visible={visible} />
    </group>
  );
}
