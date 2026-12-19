import React, { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { studioPlayback } from '../engine/PlaybackController';
import { useUIStore } from '../state/uiStore';
import type { LoadedSceneDataset } from '../types/dataset';

interface CompareSimLayerProps {
  dataset: LoadedSceneDataset;
  forceVisible?: boolean;
}

/**
 * Renders the selected policy / physics rollout trajectory in cyan translucent wireframe
 * so users can compare closed-loop Virtuoso / Isaac Lab rollouts against the reconstructed
 * human demonstration in real time.
 */
export function CompareSimLayer({ dataset, forceVisible = false }: CompareSimLayerProps) {
  const simRolloutVisible = useUIStore((s) => s.layers.simRollout);
  const selectedRolloutId = useUIStore((s) => s.selectedRolloutId);
  const groupRef = useRef<THREE.Group>(null);
  const matRef = useRef(new THREE.Matrix4());

  const activeRollout = useMemo(() => {
    if (!dataset.trajectories.rollouts.length) return null;
    return (
      dataset.trajectories.rollouts.find((r) => r.id === selectedRolloutId) ??
      dataset.trajectories.rollouts[0]
    );
  }, [dataset.trajectories.rollouts, selectedRolloutId]);

  const rolloutPathGeo = useMemo(() => {
    if (!activeRollout) return null;
    const n = dataset.trajectories.numFrames;
    const pts = new Float32Array(Math.max(2, n) * 3);
    for (let i = 0; i < n; i++) {
      pts[i * 3] = activeRollout.objectMatrices[i * 16 + 12];
      pts[i * 3 + 1] = activeRollout.objectMatrices[i * 16 + 13];
      pts[i * 3 + 2] = activeRollout.objectMatrices[i * 16 + 14];
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pts, 3));
    return geo;
  }, [activeRollout, dataset.trajectories.numFrames]);

  useEffect(() => {
    return () => {
      rolloutPathGeo?.dispose();
    };
  }, [rolloutPathGeo]);

  const show = Boolean(activeRollout && (forceVisible || simRolloutVisible));

  useFrame(() => {
    const g = groupRef.current;
    if (!g || !activeRollout || !show) return;
    const ok = studioPlayback.sampleRolloutMatrix(activeRollout.id, matRef.current);
    g.visible = ok;
    if (ok) {
      g.matrix.copy(matRef.current);
      g.matrixAutoUpdate = false;
      g.matrixWorldNeedsUpdate = true;
    }
  });

  if (!show || !activeRollout) return null;

  return (
    <group name="simulation-rollout-layer">
      <group ref={groupRef}>
        <mesh position={[0, 0.052, 0]}>
          <cylinderGeometry args={[0.046, 0.044, 0.106, 20]} />
          <meshStandardMaterial
            color="#22D3EE"
            emissive="#0891B2"
            emissiveIntensity={0.35}
            transparent
            opacity={0.38}
            wireframe
          />
        </mesh>
      </group>
      {rolloutPathGeo && (
        <line name="sim-rollout-trajectory">
          <primitive object={rolloutPathGeo} attach="geometry" />
          <lineBasicMaterial color="#22D3EE" transparent opacity={0.75} />
        </line>
      )}
    </group>
  );
}
