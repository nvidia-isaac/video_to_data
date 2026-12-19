import { create } from 'zustand';
import type {
  CameraPreset,
  CompareLayout,
  CompareSource,
  HandShadingMode,
  LayerVisibility,
  LoadedSceneDataset,
  RendererBackend,
  StudioMode,
} from '../types/dataset';

export interface CompareConfig {
  layout: CompareLayout;
  leftSource: CompareSource;
  rightSource: CompareSource;
  splitPosition: number; // 0..1
  onionOpacity: number; // 0..1
  matchVideoTone: boolean;
}

export interface RendererStatusInfo {
  requested: RendererBackend;
  active: RendererBackend;
  adapterName?: string;
  fallbackReason?: string;
  contextLost: boolean;
}

interface UIStoreState {
  mode: StudioMode;
  cameraPreset: CameraPreset;
  inspectorOpen: boolean;
  commandMenuOpen: boolean;
  layers: LayerVisibility;
  handShading: HandShadingMode;
  splatOpacity: number;
  splatPointScale: number;
  selectedRolloutId: string | null;
  selectedEntity: string | null;
  compare: CompareConfig;
  renderer: RendererStatusInfo;
  dataset: LoadedSceneDataset | null;
  isLoading: boolean;
  loadingStatus: string;
  errorMessage: string | null;
  playbackPlaying: boolean;
  playbackSpeed: number;
  playbackLoop: boolean;
  /** Incremented to trigger a canvas PNG snapshot capture */
  snapshotRequestId: number;

  setMode: (mode: StudioMode) => void;
  setCameraPreset: (preset: CameraPreset) => void;
  setInspectorOpen: (open: boolean) => void;
  toggleInspector: () => void;
  setCommandMenuOpen: (open: boolean) => void;
  toggleLayer: (key: keyof LayerVisibility) => void;
  setLayer: (key: keyof LayerVisibility, value: boolean) => void;
  setHandShading: (mode: HandShadingMode) => void;
  setSplatOpacity: (v: number) => void;
  setSplatPointScale: (v: number) => void;
  setSelectedRolloutId: (id: string | null) => void;
  setSelectedEntity: (id: string | null) => void;
  setCompareConfig: (patch: Partial<CompareConfig>) => void;
  setActiveRendererInfo: (patch: Partial<RendererStatusInfo>) => void;
  setDataset: (dataset: LoadedSceneDataset | null) => void;
  setLoading: (isLoading: boolean, status?: string) => void;
  setError: (msg: string | null) => void;
  setPlaybackPlaying: (playing: boolean) => void;
  setPlaybackSpeed: (speed: number) => void;
  setPlaybackLoop: (loop: boolean) => void;
  requestSnapshot: () => void;
}

const DEFAULT_LAYERS: LayerVisibility = {
  staticGaussians: true,
  shadowCatcher: true,
  visualMesh: false,
  collisionMesh: false,
  dynamicObject: true,
  objectAsGaussians: false,
  hands: true,
  contacts: false,
  trajectories: false,
  cameraFrustum: false,
  depthPointCloud: false,
  simRollout: false,
  reprojection2D: true,
};

export const useUIStore = create<UIStoreState>((set) => ({
  mode: 'replay',
  cameraPreset: 'orbit',
  inspectorOpen: false,
  commandMenuOpen: false,
  layers: { ...DEFAULT_LAYERS },
  handShading: 'skin',
  splatOpacity: 1.0,
  splatPointScale: 1.0,
  selectedRolloutId: null,
  selectedEntity: null,
  compare: {
    layout: 'split',
    leftSource: 'video',
    rightSource: '3dgs-pbr',
    splitPosition: 0.5,
    onionOpacity: 0.5,
    matchVideoTone: true,
  },
  renderer: {
    requested: 'spark-webgl2',
    active: 'spark-webgl2',
    adapterName: 'Spark 2.4 (GPU + WASM)',
    contextLost: false,
  },
  dataset: null,
  isLoading: true,
  loadingStatus: 'Initializing Human2Sim Studio...',
  errorMessage: null,
  playbackPlaying: true,
  playbackSpeed: 1.0,
  playbackLoop: true,
  snapshotRequestId: 0,

  setMode: (mode) =>
    set((state) => {
      if (mode === 'replay') {
        return {
          mode,
          inspectorOpen: false,
          handShading: 'skin',
          layers: {
            ...state.layers,
            staticGaussians: true,
            shadowCatcher: true,
            visualMesh: false,
            collisionMesh: false,
            contacts: false,
            trajectories: false,
            cameraFrustum: false,
            depthPointCloud: false,
          },
        };
      }
      if (mode === 'inspect') {
        return {
          mode,
          inspectorOpen: true,
          handShading: state.handShading === 'skin' ? 'translucent' : state.handShading,
          layers: {
            ...state.layers,
            contacts: true,
            trajectories: true,
            cameraFrustum: true,
          },
        };
      }
      // Compare mode: lock EgoCam by default when comparing against video
      return {
        mode,
        inspectorOpen: true,
        cameraPreset:
          state.compare.leftSource === 'video' || state.compare.rightSource === 'video'
            ? 'egocam'
            : state.cameraPreset,
      };
    }),

  setCameraPreset: (cameraPreset) => set({ cameraPreset }),
  setInspectorOpen: (inspectorOpen) => set({ inspectorOpen }),
  toggleInspector: () => set((s) => ({ inspectorOpen: !s.inspectorOpen })),
  setCommandMenuOpen: (commandMenuOpen) => set({ commandMenuOpen }),
  toggleLayer: (key) =>
    set((s) => ({
      layers: { ...s.layers, [key]: !s.layers[key] },
    })),
  setLayer: (key, value) =>
    set((s) => ({
      layers: { ...s.layers, [key]: value },
    })),
  setHandShading: (handShading) => set({ handShading }),
  setSplatOpacity: (splatOpacity) => set({ splatOpacity }),
  setSplatPointScale: (splatPointScale) => set({ splatPointScale }),
  setSelectedRolloutId: (selectedRolloutId) => set({ selectedRolloutId }),
  setSelectedEntity: (selectedEntity) => set({ selectedEntity }),
  setCompareConfig: (patch) =>
    set((s) => ({
      compare: { ...s.compare, ...patch },
    })),
  setActiveRendererInfo: (patch) =>
    set((s) => ({
      renderer: { ...s.renderer, ...patch },
    })),
  setDataset: (dataset) =>
    set((s) => ({
      dataset,
      selectedRolloutId: dataset?.trajectories.rollouts[0]?.id ?? null,
      isLoading: false,
      errorMessage: null,
      layers: {
        ...s.layers,
        simRollout: Boolean(dataset?.trajectories.rollouts.length && s.mode === 'inspect'),
      },
    })),
  setLoading: (isLoading, loadingStatus) =>
    set((s) => ({
      isLoading,
      loadingStatus: loadingStatus ?? s.loadingStatus,
    })),
  setError: (errorMessage) => set({ errorMessage, isLoading: false }),
  setPlaybackPlaying: (playbackPlaying) => set({ playbackPlaying }),
  setPlaybackSpeed: (playbackSpeed) => set({ playbackSpeed }),
  setPlaybackLoop: (playbackLoop) => set({ playbackLoop }),
  requestSnapshot: () => set((s) => ({ snapshotRequestId: s.snapshotRequestId + 1 })),
}));
