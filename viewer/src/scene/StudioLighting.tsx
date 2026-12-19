import React, { useEffect, useMemo } from 'react';
import { useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { EnvLightingConfig } from '../types/dataset';

interface StudioLightingProps {
  lighting: EnvLightingConfig;
}

/**
 * Configures physical studio lighting from `env_lighting.json`:
 * - Dominant shadow-casting directional light aligned with the reconstructed lighting estimate
 * - Calibrated soft shadow frustum around the tabletop manipulation workspace
 * - Hemisphere ambient bounce + procedural PMREM RoomEnvironment IBL (works offline in both WebGPU & WebGL2)
 */
export function StudioLighting({ lighting }: StudioLightingProps) {
  const { scene, renderer } = useThree();

  // Build procedural PMREM studio IBL without external HDR network requests
  useEffect(() => {
    let pmrem: THREE.PMREMGenerator | null = null;
    let envRT: THREE.RenderTarget | null = null;
    let roomEnv: RoomEnvironment | null = null;

    try {
      // PMREMGenerator supports both WebGLRenderer and WebGPURenderer in Three r187
      pmrem = new THREE.PMREMGenerator(renderer as unknown as THREE.WebGLRenderer);
      roomEnv = new RoomEnvironment();
      envRT = pmrem.fromScene(roomEnv, 0.04);
      scene.environment = envRT.texture;
      scene.environmentIntensity = 0.85;
    } catch {
      // Gracefully continue with direct + hemisphere lights if headless context lacks PMREM support
    }

    return () => {
      scene.environment = null;
      envRT?.dispose();
      roomEnv?.dispose();
      pmrem?.dispose();
    };
  }, [scene, renderer]);

  const lightPos = useMemo<[number, number, number]>(() => {
    const [dx, dy, dz] = lighting.dominantLight.direction;
    const len = Math.hypot(dx, dy, dz) || 1;
    return [(dx / len) * 2.8, Math.max(1.2, (dy / len) * 2.8), (dz / len) * 2.8];
  }, [lighting.dominantLight.direction]);

  const domColor = useMemo(
    () => new THREE.Color(...lighting.dominantLight.color),
    [lighting.dominantLight.color],
  );
  const skyColor = useMemo(
    () => new THREE.Color(...lighting.ambient.skyColor),
    [lighting.ambient.skyColor],
  );
  const groundColor = useMemo(
    () => new THREE.Color(...lighting.ambient.groundColor),
    [lighting.ambient.groundColor],
  );

  return (
    <>
      <hemisphereLight
        args={[skyColor, groundColor, lighting.ambient.intensity]}
      />
      <directionalLight
        position={lightPos}
        color={domColor}
        intensity={lighting.dominantLight.intensity}
        castShadow={lighting.dominantLight.castShadow !== false}
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-near={0.2}
        shadow-camera-far={9}
        shadow-camera-left={-1.1}
        shadow-camera-right={1.1}
        shadow-camera-top={1.1}
        shadow-camera-bottom={-1.1}
        shadow-bias={-0.0004}
        shadow-normalBias={0.015}
      />
      {/* Subtle cool rim fill for form separation on dark backgrounds */}
      <directionalLight position={[-1.8, 1.4, -1.6]} color="#9ec5ff" intensity={0.65} />
    </>
  );
}
