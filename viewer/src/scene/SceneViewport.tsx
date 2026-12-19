import React, { Component, useCallback, useEffect } from 'react';
import { useThree } from '@react-three/fiber';
import { Canvas } from '@react-three/fiber/legacy';
import * as THREE from 'three';
import { useUIStore } from '../state/uiStore';
import type { CompareSource, LoadedSceneDataset } from '../types/dataset';
import { CameraSystem } from './CameraSystem';
import { CompareSimLayer } from './CompareSimLayer';
import { DynamicObjectNode } from './DynamicObjectNode';
import { InspectOverlays } from './InspectOverlays';
import { ManoHandNode } from './ManoHandNode';
import { SparkRendererHost } from './SparkSplatLayer';
import { StaticSceneLayer } from './StaticSceneLayer';
import { StudioLighting } from './StudioLighting';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class CanvasErrorBoundary extends Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error?.message || '3D Renderer Error' };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex h-full w-full flex-col items-center justify-center gap-3 bg-[#0E1013] p-6 text-center">
          <div className="text-sm font-medium text-rose-400">3D Viewport Recovery</div>
          <p className="max-w-md text-xs text-zinc-400">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-100 hover:bg-zinc-700"
          >
            Retry Renderer
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

/**
 * Listens for GPU context loss / restoration and updates tone mapping cleanly.
 */
function RendererGuards({ matchVideoTone }: { matchVideoTone: boolean }) {
  const { renderer } = useThree() as unknown as {
    renderer: THREE.WebGLRenderer;
  };
  const setActiveRendererInfo = useUIStore((s) => s.setActiveRendererInfo);

  useEffect(() => {
    if (!renderer) return;
    renderer.toneMapping = matchVideoTone
      ? THREE.NoToneMapping
      : THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = matchVideoTone ? 1.0 : 1.05;
  }, [renderer, matchVideoTone]);

  useEffect(() => {
    const dom = renderer?.domElement;
    if (!dom) return;
    const onLost = (e: Event) => {
      e.preventDefault();
      setActiveRendererInfo({ contextLost: true });
    };
    const onRestored = () => {
      setActiveRendererInfo({ contextLost: false });
    };
    dom.addEventListener('webglcontextlost', onLost);
    dom.addEventListener('webglcontextrestored', onRestored);
    return () => {
      dom.removeEventListener('webglcontextlost', onLost);
      dom.removeEventListener('webglcontextrestored', onRestored);
    };
  }, [renderer, setActiveRendererInfo]);

  return null;
}

interface SceneViewportProps {
  dataset: LoadedSceneDataset;
  overrideSource?: Exclude<CompareSource, 'video'>;
}

/**
 * Single highest-performance, highest-quality 3D Viewport:
 * R3F v10 + `THREE.WebGLRenderer(antialias: false)` + `@sparkjsdev/spark@2.4.0`
 * (`SparkRenderer` with 2DGS/3DGS anisotropic EWA splatting, SH0-SH3, and WASM Worker radix sort).
 */
export function SceneViewport({ dataset, overrideSource }: SceneViewportProps) {
  const mode = useUIStore((s) => s.mode);
  const matchVideoTone = useUIStore(
    (s) => s.mode === 'compare' && s.compare.matchVideoTone,
  );
  const setActiveRendererInfo = useUIStore((s) => s.setActiveRendererInfo);

  const createRenderer = useCallback(
    (defaultProps: { canvas?: HTMLCanvasElement | OffscreenCanvas }) => {
      const canvas = defaultProps.canvas as HTMLCanvasElement | undefined;
      // Spark 2.4 recommends antialias: false for peak 3DGS GPU fill-rate throughput
      const glRenderer = new THREE.WebGLRenderer({
        canvas,
        antialias: false,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true,
      });
      glRenderer.shadowMap.enabled = true;
      glRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
      glRenderer.toneMapping = THREE.ACESFilmicToneMapping;
      glRenderer.toneMappingExposure = 1.05;
      glRenderer.outputColorSpace = THREE.SRGBColorSpace;
      setActiveRendererInfo({
        active: 'spark-webgl2',
        adapterName: 'Spark 2.4 (GPU + WASM)',
        contextLost: false,
      });
      return glRenderer;
    },
    [setActiveRendererInfo],
  );

  const staticOverride =
    overrideSource === '3dgs-pbr' ||
    overrideSource === 'visual-mesh' ||
    overrideSource === 'collision-mesh'
      ? overrideSource
      : undefined;

  return (
    <CanvasErrorBoundary>
      <Canvas
        dpr={[1, 1.5]}
        camera={{ position: [0.55, 0.56, 0.72], fov: 44, near: 0.02, far: 100 }}
        gl={createRenderer as unknown as never}
        style={{ width: '100%', height: '100%', display: 'block' }}
      >
        <SparkRendererHost>
          <color attach="background" args={['#0E1013']} />
          <RendererGuards matchVideoTone={matchVideoTone} />
          <StudioLighting lighting={dataset.lighting} />
          <CameraSystem intrinsics={dataset.intrinsics} />

          <StaticSceneLayer
            dataset={dataset}
            overrideSource={staticOverride}
          />

          <DynamicObjectNode
            dataset={dataset}
            forceGaussians={overrideSource === 'object-3dgs'}
            wireframeCollision={overrideSource === 'collision-mesh'}
          />

          {overrideSource !== 'collision-mesh' && <ManoHandNode />}

          {(mode === 'inspect' || overrideSource === undefined) && (
            <InspectOverlays dataset={dataset} />
          )}

          <CompareSimLayer
            dataset={dataset}
            forceVisible={overrideSource === 'sim-rollout'}
          />
        </SparkRendererHost>
      </Canvas>
    </CanvasErrorBoundary>
  );
}
