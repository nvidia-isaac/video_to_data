import { useEffect } from 'react';
import { createAgent } from '@ui-sdk/react/agent';
import { studioPlayback } from '../../engine/PlaybackController';
import { useUIStore } from '../../state/uiStore';
import type { CameraPreset, LayerVisibility, StudioMode } from '../../types/dataset';

export interface Human2SimAgentBridge {
  snapshotUI: () => unknown;
  getState: () => {
    mode: StudioMode;
    cameraPreset: CameraPreset;
    frame: number;
    numFrames: number;
    rendererBackend: string;
    datasetName: string | null;
    diagnostics: ReturnType<typeof studioPlayback.getDiagnosticsAt>;
  };
  setMode: (mode: StudioMode) => void;
  setCameraPreset: (preset: CameraPreset) => void;
  seekFrame: (frame: number) => void;
  toggleLayer: (key: keyof LayerVisibility) => void;
}

declare global {
  interface Window {
    __HUMAN2SIM_STUDIO__?: Human2SimAgentBridge;
  }
}

/**
 * Registers the Vercel UI SDK Agent observer + Human2Sim Studio command bridge
 * on `window.__HUMAN2SIM_STUDIO__` so automated evaluation or agent tooling can inspect
 * UI state and drive Replay / Inspect / Compare transitions cleanly.
 */
export function AgentBridge() {
  useEffect(() => {
    const uiAgent = createAgent();
    const bridge: Human2SimAgentBridge = {
      snapshotUI: () => uiAgent.snapshot(),
      getState: () => {
        const s = useUIStore.getState();
        return {
          mode: s.mode,
          cameraPreset: s.cameraPreset,
          frame: studioPlayback.currentFrame,
          numFrames: studioPlayback.numFrames,
          rendererBackend: s.renderer.active,
          datasetName: s.dataset?.name ?? null,
          diagnostics: studioPlayback.getDiagnosticsAt(),
        };
      },
      setMode: (mode) => useUIStore.getState().setMode(mode),
      setCameraPreset: (preset) => useUIStore.getState().setCameraPreset(preset),
      seekFrame: (frame) => studioPlayback.seekFrame(frame),
      toggleLayer: (key) => useUIStore.getState().toggleLayer(key),
    };

    window.__HUMAN2SIM_STUDIO__ = bridge;
    return () => {
      if (window.__HUMAN2SIM_STUDIO__ === bridge) {
        delete window.__HUMAN2SIM_STUDIO__;
      }
    };
  }, []);

  return null;
}
