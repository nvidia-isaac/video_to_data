import React, { useEffect, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import type { GaussianSplatData } from '../types/dataset';

interface SparkRendererHostProps {
  children?: React.ReactNode;
}

/**
 * Mounts `@sparkjsdev/spark@2.4.0` `SparkRenderer` configured for maximum visual quality
 * and 60 FPS GPU/WASM performance:
 * - True anisotropic 3DGS + 2DGS (`enable2DGS: true`) EWA covariance projection
 * - Full degree-3 Spherical Harmonics view-dependent shading
 * - Anti-aliased Mip-Splatting EWA kernel (`blurAmount: 0.3`)
 * - Background WASM Web Worker radix sorting (zero main-thread jank)
 */
export function SparkRendererHost({ children }: SparkRendererHostProps) {
  const { scene, renderer } = useThree();
  const sparkRef = useRef<SparkRenderer | null>(null);

  useEffect(() => {
    const gl = renderer as unknown as THREE.WebGLRenderer;
    if (!gl || !(gl instanceof THREE.WebGLRenderer)) {
      return;
    }

    const spark = new SparkRenderer({
      renderer: gl,
      enable2DGS: true,
      maxStdDev: Math.sqrt(8),
      blurAmount: 0.3,
      minAlpha: 1.5 / 255.0,
      autoUpdate: true,
    });
    scene.add(spark);
    sparkRef.current = spark;

    return () => {
      scene.remove(spark);
      if (typeof (spark as unknown as { dispose?: () => void }).dispose === 'function') {
        (spark as unknown as { dispose: () => void }).dispose();
      }
      sparkRef.current = null;
    };
  }, [scene, renderer]);

  return <>{children}</>;
}

interface SparkSplatObjectProps {
  url?: string;
  fileName?: string;
  splats?: GaussianSplatData;
  opacity?: number;
  visible?: boolean;
  worldUp?: 'y' | 'z';
}

/**
 * High-performance Spark 2.4 `SplatMesh`:
 * Streams `.spz`, `.ply`, or `.rad` directly via URL (zero main-thread JS parsing!)
 * or from raw `Uint8Array` bytes (for drag-and-drop local folders).
 */
export function SparkSplatObject({
  url,
  fileName,
  splats,
  opacity = 1.0,
  visible = true,
  worldUp = 'y',
}: SparkSplatObjectProps) {
  const groupRef = useRef<THREE.Group>(null);
  const meshRef = useRef<SplatMesh | null>(null);
  const { renderer } = useThree();

  useEffect(() => {
    const group = groupRef.current;
    if (!group) return;
    if (!(renderer instanceof THREE.WebGLRenderer)) return;

    let splatMesh: SplatMesh | null = null;
    if (url) {
      splatMesh = new SplatMesh({
        url,
        fileName: fileName ?? splats?.fileName ?? 'scene.spz',
      });
    } else if (splats?.rawBytes && splats.rawBytes.byteLength > 0) {
      const bytesCopy = new Uint8Array(splats.rawBytes.byteLength);
      bytesCopy.set(splats.rawBytes);
      splatMesh = new SplatMesh({
        fileBytes: bytesCopy,
        fileName: fileName ?? splats.fileName ?? 'scene.spz',
      });
    } else {
      return;
    }

    splatMesh.visible = visible;
    splatMesh.opacity = opacity;
    group.add(splatMesh);
    meshRef.current = splatMesh;

    return () => {
      if (splatMesh) {
        group.remove(splatMesh);
        splatMesh.dispose();
      }
      meshRef.current = null;
    };
  }, [url, fileName, splats, renderer]);

  useEffect(() => {
    if (meshRef.current) {
      meshRef.current.visible = visible;
      meshRef.current.opacity = opacity;
    }
  }, [visible, opacity]);

  return <group ref={groupRef} rotation={worldUp === 'z' ? [-Math.PI / 2, 0, 0] : [0, 0, 0]} />;
}
