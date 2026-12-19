import React, { useEffect, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { disposeObject3D } from '../engine/ResourceManager';
import { Z_UP_TO_Y_UP } from '../engine/cameraMath';
import { useUIStore } from '../state/uiStore';
import type { LoadedSceneDataset } from '../types/dataset';
import { SparkSplatObject } from './SparkSplatLayer';

interface StaticSceneLayerProps {
  dataset: LoadedSceneDataset;
  overrideSource?: '3dgs-pbr' | 'visual-mesh' | 'collision-mesh';
}

async function loadExternalMesh(
  url: string,
  format: 'glb' | 'obj' | 'ply',
  worldUp: 'y' | 'z',
): Promise<THREE.Object3D> {
  if (format === 'glb') {
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(url);
    if (worldUp === 'z') gltf.scene.applyMatrix4(Z_UP_TO_Y_UP);
    return gltf.scene;
  }
  const loader = new OBJLoader();
  const obj = await loader.loadAsync(url);
  if (worldUp === 'z') obj.applyMatrix4(Z_UP_TO_Y_UP);
  return obj;
}

/**
 * Renders the static environment:
 * 1. Static 3D Gaussian Splats (`static_gaussians.spz` / `scene_gaussians.ply`) via
 *    native WebGPU TSL SplatMesh OR Spark 2.4.0 SplatMesh depending on active backend.
 * 2. Invisible `ShadowCatcherProxy` (`THREE.ShadowMaterial`) aligned to `visual_mesh` or
 *    the calibrated tabletop plane so dynamic objects & hands cast realistic shadows onto 3DGS.
 * 3. Optional Visual Mesh and Collision Mesh wireframe layers for Inspect / Compare modes.
 */
export function StaticSceneLayer({ dataset, overrideSource }: StaticSceneLayerProps) {
  const layers = useUIStore((s) => s.layers);
  const splatOpacity = useUIStore((s) => s.splatOpacity);

  const [visualObj, setVisualObj] = useState<THREE.Object3D | null>(null);
  const [collisionObj, setCollisionObj] = useState<THREE.Object3D | null>(null);

  // Load external visual mesh if provided
  useEffect(() => {
    let cancelled = false;
    let loaded: THREE.Object3D | null = null;
    if (!dataset.visualMeshUrl || !dataset.visualMeshFormat || dataset.visualMeshFormat === 'ply') {
      setVisualObj(null);
      return;
    }
    loadExternalMesh(dataset.visualMeshUrl, dataset.visualMeshFormat, dataset.worldUp)
      .then((obj) => {
        if (cancelled) {
          disposeObject3D(obj);
          return;
        }
        obj.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const m = child as THREE.Mesh;
            m.receiveShadow = true;
            m.castShadow = false;
          }
        });
        loaded = obj;
        setVisualObj(obj);
      })
      .catch(() => {
        if (!cancelled) setVisualObj(null);
      });

    return () => {
      cancelled = true;
      if (loaded) disposeObject3D(loaded);
    };
  }, [dataset.visualMeshUrl, dataset.visualMeshFormat, dataset.worldUp]);

  // Load external collision mesh if provided
  useEffect(() => {
    let cancelled = false;
    let loaded: THREE.Object3D | null = null;
    if (!dataset.collisionMeshUrl || !dataset.collisionMeshFormat) {
      setCollisionObj(null);
      return;
    }
    loadExternalMesh(dataset.collisionMeshUrl, dataset.collisionMeshFormat, dataset.worldUp)
      .then((obj) => {
        if (cancelled) {
          disposeObject3D(obj);
          return;
        }
        const wireMat = new THREE.MeshBasicMaterial({
          color: '#38BDF8',
          wireframe: true,
          transparent: true,
          opacity: 0.45,
        });
        obj.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            (child as THREE.Mesh).material = wireMat;
          }
        });
        loaded = obj;
        setCollisionObj(obj);
      })
      .catch(() => {
        if (!cancelled) setCollisionObj(null);
      });

    return () => {
      cancelled = true;
      if (loaded) disposeObject3D(loaded);
    };
  }, [dataset.collisionMeshUrl, dataset.collisionMeshFormat, dataset.worldUp]);

  const showSplats =
    overrideSource !== undefined
      ? overrideSource === '3dgs-pbr'
      : layers.staticGaussians;
  const showVisual =
    overrideSource !== undefined
      ? overrideSource === 'visual-mesh'
      : layers.visualMesh;
  const showCollision =
    overrideSource !== undefined
      ? overrideSource === 'collision-mesh'
      : layers.collisionMesh;

  return (
    <group name="static-scene-layer">
      {/* 1. Static 3DGS / 2DGS via Spark 2.4 (GPU anisotropic EWA + SH + WASM Worker sort) */}
      {(dataset.staticSplatUrl || dataset.staticSplats) && showSplats && (
        <SparkSplatObject
          url={dataset.staticSplatUrl}
          fileName={dataset.staticSplatFileName}
          splats={dataset.staticSplats}
          opacity={splatOpacity}
          visible={showSplats}
          worldUp={dataset.worldUp}
        />
      )}

      {/* 2. Invisible ShadowCatcherProxy only for procedural tabletop sample where ground is y=0 */}
      {layers.shadowCatcher && dataset.proceduralPreset === 'tabletop-mug' && (
        <mesh
          name="shadow-catcher-proxy"
          rotation={[-Math.PI / 2, 0, 0]}
          position={[0, 0.002, 0]}
          receiveShadow
          renderOrder={2}
        >
          <planeGeometry args={[1.6, 1.2]} />
          <shadowMaterial transparent opacity={0.44} color="#05070B" depthWrite={false} />
        </mesh>
      )}

      {/* 3. Visual Mesh (external or procedural studio workbench proxy) */}
      {showVisual && (
        visualObj ? (
          <primitive object={visualObj} />
        ) : (
          <group name="procedural-visual-workbench">
            <mesh position={[0, -0.02, 0]} receiveShadow>
              <boxGeometry args={[1.5, 0.04, 1.1]} />
              <meshStandardMaterial color="#4A3A2D" roughness={0.78} metalness={0.05} />
            </mesh>
            <mesh position={[0, 0.002, 0]} receiveShadow>
              <boxGeometry args={[0.72, 0.004, 0.48]} />
              <meshStandardMaterial color="#1F2430" roughness={0.85} metalness={0.05} />
            </mesh>
            <mesh position={[0.21, 0.004, -0.02]} receiveShadow>
              <cylinderGeometry args={[0.075, 0.075, 0.006, 36]} />
              <meshStandardMaterial color="#587085" roughness={0.6} metalness={0.1} />
            </mesh>
          </group>
        )
      )}

      {/* 4. Collision Mesh Wireframe (Inspect / Compare) */}
      {showCollision && (
        collisionObj ? (
          <primitive object={collisionObj} />
        ) : (
          <group name="procedural-collision-proxy">
            <mesh position={[0, -0.02, 0]}>
              <boxGeometry args={[1.5, 0.04, 1.1, 8, 1, 6]} />
              <meshBasicMaterial color="#38BDF8" wireframe transparent opacity={0.42} />
            </mesh>
            <mesh position={[-0.36, 0.035, -0.24]}>
              <boxGeometry args={[0.09, 0.06, 0.09, 2, 2, 2]} />
              <meshBasicMaterial color="#38BDF8" wireframe transparent opacity={0.55} />
            </mesh>
          </group>
        )
      )}

      {/* Subtle studio ground reference grid in Inspect mode */}
      {showCollision && (
        <gridHelper args={[2.0, 20, '#38BDF8', '#1E2633']} position={[0, 0.001, 0]} />
      )}
    </group>
  );
}
