import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MTLLoader } from 'three/examples/jsm/loaders/MTLLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { studioPlayback } from '../engine/PlaybackController';
import { disposeObject3D } from '../engine/ResourceManager';
import { useUIStore } from '../state/uiStore';
import type { LoadedSceneDataset } from '../types/dataset';
import { SparkSplatObject } from './SparkSplatLayer';

interface DynamicObjectNodeProps {
  dataset: LoadedSceneDataset;
  forceGaussians?: boolean;
  wireframeCollision?: boolean;
}

/**
 * Normalize materials on loaded GLB/OBJ dynamic objects so trimesh-exported vertex-colored
 * meshes (which default to glTF metallicFactor=1.0) never render pitch-black!
 */
function normalizeDynamicObjectMaterials(root: THREE.Object3D): void {
  root.traverse((child) => {
    if (!(child as THREE.Mesh).isMesh) return;
    const mesh = child as THREE.Mesh;
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const geo = mesh.geometry;
    if (geo && !geo.attributes.normal) {
      geo.computeVertexNormals();
    }
    const hasVertexColors = Boolean(geo?.attributes?.color);

    const fixMat = (m: THREE.Material): THREE.Material => {
      if (m instanceof THREE.MeshStandardMaterial || m instanceof THREE.MeshPhysicalMaterial) {
        if (hasVertexColors && !m.map) {
          m.vertexColors = true;
          m.color.set('#ffffff');
          // trimesh exports vertex-colored GLBs with glTF default metallicFactor=1.0,
          // which turns dielectric surfaces pitch-black without a matching metalnessMap!
          if (!m.metalnessMap && m.metalness > 0.85) {
            m.metalness = 0.08;
          }
          if (!m.roughnessMap && m.roughness > 0.85) {
            m.roughness = 0.55;
          }
        }
        m.envMapIntensity = 1.05;
        m.side = THREE.DoubleSide;
        m.needsUpdate = true;
        return m;
      }
      if (hasVertexColors) {
        return new THREE.MeshStandardMaterial({
          color: '#ffffff',
          vertexColors: true,
          roughness: 0.55,
          metalness: 0.08,
          side: THREE.DoubleSide,
        });
      }
      return m;
    };

    if (!mesh.material) {
      mesh.material = new THREE.MeshStandardMaterial({
        color: hasVertexColors ? '#ffffff' : '#C86D52',
        vertexColors: hasVertexColors,
        roughness: 0.5,
        metalness: 0.08,
        side: THREE.DoubleSide,
      });
    } else if (Array.isArray(mesh.material)) {
      mesh.material = mesh.material.map(fixMat);
    } else {
      mesh.material = fixMat(mesh.material);
    }
  });
}

/**
 * Procedural high-craft PBR ceramic studio mug geometry for the built-in sample scene.
 */
function ProceduralCeramicMug({ wireframe = false }: { wireframe?: boolean }) {
  const { bodyGeo, handleGeo, rimGeo } = useMemo(() => {
    // Lathe profile for ceramic mug (outer + inner wall)
    const pts: THREE.Vector2[] = [
      new THREE.Vector2(0.0, 0.0),
      new THREE.Vector2(0.041, 0.0),
      new THREE.Vector2(0.044, 0.008),
      new THREE.Vector2(0.044, 0.098),
      new THREE.Vector2(0.042, 0.105),
      new THREE.Vector2(0.038, 0.105),
      new THREE.Vector2(0.037, 0.012),
      new THREE.Vector2(0.0, 0.012),
    ];
    const body = new THREE.LatheGeometry(pts, 40);
    body.computeVertexNormals();

    const handle = new THREE.TorusGeometry(0.029, 0.0065, 16, 28, Math.PI * 1.15);
    const rim = new THREE.TorusGeometry(0.041, 0.0028, 12, 40);
    return { bodyGeo: body, handleGeo: handle, rimGeo: rim };
  }, []);

  useEffect(() => {
    return () => {
      bodyGeo.dispose();
      handleGeo.dispose();
      rimGeo.dispose();
    };
  }, [bodyGeo, handleGeo, rimGeo]);

  if (wireframe) {
    return (
      <group>
        <mesh geometry={bodyGeo}>
          <meshBasicMaterial color="#F59E0B" wireframe transparent opacity={0.7} />
        </mesh>
        <mesh geometry={handleGeo} position={[0.041, 0.054, 0]} rotation={[0, 0, -Math.PI * 0.56]}>
          <meshBasicMaterial color="#F59E0B" wireframe transparent opacity={0.7} />
        </mesh>
      </group>
    );
  }

  return (
    <group>
      <mesh geometry={bodyGeo} castShadow receiveShadow>
        <meshPhysicalMaterial
          color="#D2553B"
          roughness={0.22}
          metalness={0.04}
          clearcoat={0.75}
          clearcoatRoughness={0.16}
        />
      </mesh>
      <mesh
        geometry={handleGeo}
        position={[0.041, 0.054, 0]}
        rotation={[0, 0, -Math.PI * 0.56]}
        castShadow
        receiveShadow
      >
        <meshPhysicalMaterial
          color="#D2553B"
          roughness={0.24}
          metalness={0.04}
          clearcoat={0.75}
          clearcoatRoughness={0.16}
        />
      </mesh>
      <mesh geometry={rimGeo} position={[0, 0.104, 0]} rotation={[Math.PI / 2, 0, 0]} castShadow>
        <meshStandardMaterial color="#EFE7DC" roughness={0.28} metalness={0.02} />
      </mesh>
    </group>
  );
}

/**
 * Dynamic manipulated object rendered with PBR GLB/OBJ (or dynamic 3DGS toggle).
 * ZERO-RE-RENDER: reads `studioPlayback.sampleObjectMatrix()` directly in `useFrame`
 * and mutates `groupRef.current.matrix` directly with `matrixAutoUpdate={false}`.
 */
export function DynamicObjectNode({
  dataset,
  forceGaussians = false,
  wireframeCollision = false,
}: DynamicObjectNodeProps) {
  const groupRef = useRef<THREE.Group>(null);
  const visible = useUIStore((s) => s.layers.dynamicObject);
  const objectAsGaussians = useUIStore((s) => s.layers.objectAsGaussians) || forceGaussians;
  const splatOpacity = useUIStore((s) => s.splatOpacity);

  const [loadedMesh, setLoadedMesh] = useState<THREE.Object3D | null>(null);
  const tmpMat = useRef(new THREE.Matrix4());

  useEffect(() => {
    let cancelled = false;
    let obj: THREE.Object3D | null = null;

    if (!dataset.objectMeshUrl) {
      setLoadedMesh(null);
      return;
    }

    const load = async () => {
      if (dataset.objectMeshFormat === 'glb') {
        const loader = new GLTFLoader();
        const gltf = await loader.loadAsync(dataset.objectMeshUrl!);
        return gltf.scene;
      }
      const objLoader = new OBJLoader();
      if (dataset.objectMtlUrl) {
        try {
          const mtlLoader = new MTLLoader();
          const mtl = await mtlLoader.loadAsync(dataset.objectMtlUrl);
          mtl.preload();
          objLoader.setMaterials(mtl);
        } catch {
          // Proceed with default PBR material
        }
      }
      const loadedObj = await objLoader.loadAsync(dataset.objectMeshUrl!);
      loadedObj.traverse((c) => {
        if ((c as THREE.Mesh).isMesh) {
          const m = c as THREE.Mesh;
          if (!m.material) {
            m.material = new THREE.MeshStandardMaterial({
              color: '#C86D52',
              roughness: 0.35,
              metalness: 0.08,
            });
          }
        }
      });
      return loadedObj;
    };

    load()
      .then((res) => {
        if (cancelled) {
          disposeObject3D(res);
          return;
        }
        normalizeDynamicObjectMaterials(res);
        obj = res;
        setLoadedMesh(res);
      })
      .catch(() => {
        if (!cancelled) setLoadedMesh(null);
      });

    return () => {
      cancelled = true;
      if (obj) disposeObject3D(obj);
    };
  }, [dataset.objectMeshUrl, dataset.objectMeshFormat, dataset.objectMtlUrl]);

  useFrame(() => {
    const group = groupRef.current;
    if (!group) return;
    const ok = studioPlayback.sampleObjectMatrix(tmpMat.current);
    group.visible = visible && ok;
    if (group.visible) {
      group.matrix.copy(tmpMat.current);
      group.matrixWorldNeedsUpdate = true;
    }
  });

  const useSplatView = objectAsGaussians && Boolean(dataset.objectSplatUrl || dataset.objectSplats);

  return (
    <group ref={groupRef} name="dynamic-object-node" matrixAutoUpdate={false}>
      {useSplatView ? (
        <SparkSplatObject
          url={dataset.objectSplatUrl}
          fileName={dataset.objectSplatFileName}
          splats={dataset.objectSplats}
          opacity={splatOpacity}
        />
      ) : loadedMesh ? (
        <primitive object={loadedMesh} />
      ) : (
        <ProceduralCeramicMug wireframe={wireframeCollision} />
      )}
    </group>
  );
}
