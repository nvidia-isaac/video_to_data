import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Upload } from 'lucide-react';
import {
  collectDroppedFiles,
  loadDefaultSampleDataset,
  loadFromFileEntries,
  pickLocalDirectory,
} from './engine/DatasetLoader';
import { studioPlayback } from './engine/PlaybackController';
import { studioResources } from './engine/ResourceManager';
import { SceneViewport } from './scene/SceneViewport';
import { useUIStore } from './state/uiStore';
import type { LoadedSceneDataset } from './types/dataset';
import { CompareSplitHandle, VideoSourcePane } from './ui/CompareOverlay';
import { InspectorDrawer } from './ui/InspectorDrawer';
import { PlaybackTimeline } from './ui/PlaybackTimeline';
import { AgentBridge, StudioCommandMenu, type StudioCommandAction } from './ui/primitives';
import { TopToolbar } from './ui/TopToolbar';

export function App() {
  const mode = useUIStore((s) => s.mode);
  const compare = useUIStore((s) => s.compare);
  const layers = useUIStore((s) => s.layers);
  const renderer = useUIStore((s) => s.renderer);
  const dataset = useUIStore((s) => s.dataset);
  const isLoading = useUIStore((s) => s.isLoading);
  const loadingStatus = useUIStore((s) => s.loadingStatus);
  const errorMessage = useUIStore((s) => s.errorMessage);
  const commandMenuOpen = useUIStore((s) => s.commandMenuOpen);

  const setDataset = useUIStore((s) => s.setDataset);
  const setLoading = useUIStore((s) => s.setLoading);
  const setError = useUIStore((s) => s.setError);
  const setMode = useUIStore((s) => s.setMode);
  const setCameraPreset = useUIStore((s) => s.setCameraPreset);
  const setCompareConfig = useUIStore((s) => s.setCompareConfig);
  const setCommandMenuOpen = useUIStore((s) => s.setCommandMenuOpen);
  const setPlaybackPlaying = useUIStore((s) => s.setPlaybackPlaying);
  const toggleInspector = useUIStore((s) => s.toggleInspector);
  const toggleLayer = useUIStore((s) => s.toggleLayer);
  const requestSnapshot = useUIStore((s) => s.requestSnapshot);

  const [dragActive, setDragActive] = useState(false);
  const activeDatasetRef = useRef<LoadedSceneDataset | null>(null);

  const activateDataset = useCallback(
    (next: LoadedSceneDataset) => {
      if (activeDatasetRef.current) {
        for (const url of activeDatasetRef.current.blobUrls) {
          studioResources.trackBlobUrl(url);
        }
        studioResources.disposeAll();
      }
      activeDatasetRef.current = next;
      studioPlayback.loadTrajectories(next.trajectories);
      setDataset(next);
    },
    [setDataset],
  );

  const loadSample = useCallback(async () => {
    setLoading(true, 'Loading Human2Sim Sample Pack...');
    try {
      const ds = await loadDefaultSampleDataset();
      activateDataset(ds);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [activateDataset, setError, setLoading]);

  useEffect(() => {
    void loadSample();
    return () => {
      if (activeDatasetRef.current) {
        for (const url of activeDatasetRef.current.blobUrls) {
          studioResources.trackBlobUrl(url);
        }
        studioResources.disposeAll();
      }
    };
  }, [loadSample]);

  // Global keyboard shortcuts (Space play/pause, Left/Right frame step, 1/2/3 mode, E EgoCam, I Inspector)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.code === 'Space') {
        e.preventDefault();
        setPlaybackPlaying(!studioPlayback.isPlaying);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setPlaybackPlaying(false);
        studioPlayback.stepFrame(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setPlaybackPlaying(false);
        studioPlayback.stepFrame(1);
      } else if (e.key === '1') {
        setMode('replay');
      } else if (e.key === '2') {
        setMode('inspect');
      } else if (e.key === '3') {
        setMode('compare');
      } else if (e.key.toLowerCase() === 'e') {
        setCameraPreset(useUIStore.getState().cameraPreset === 'egocam' ? 'orbit' : 'egocam');
      } else if (e.key.toLowerCase() === 'i') {
        toggleInspector();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [setCameraPreset, setMode, setPlaybackPlaying, toggleInspector]);

  const handleImportDirectory = useCallback(async () => {
    try {
      setLoading(true, 'Selecting local scene directory...');
      const picked = await pickLocalDirectory();
      if (!picked) {
        setLoading(false);
        return;
      }
      setLoading(true, `Loading ${picked.name}...`);
      const ds = await loadFromFileEntries(picked.entries, picked.name);
      activateDataset(ds);
    } catch (err) {
      // User cancelled picker -> keep existing dataset cleanly
      if (err instanceof DOMException && err.name === 'AbortError') {
        setLoading(false);
        return;
      }
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [activateDataset, setError, setLoading]);

  const handleDrop = useCallback(
    async (e: React.DragEvent) => {
      e.preventDefault();
      setDragActive(false);
      try {
        setLoading(true, 'Reading dropped files...');
        const dropped = await collectDroppedFiles(e.dataTransfer);
        if (!dropped.entries.length) {
          setLoading(false);
          return;
        }
        setLoading(true, `Parsing ${dropped.name}...`);
        const ds = await loadFromFileEntries(dropped.entries, dropped.name);
        activateDataset(ds);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [activateDataset, setError, setLoading],
  );

  const commandActions: StudioCommandAction[] = useMemo(
    () => [
      { id: 'mode-replay', group: 'Modes', label: 'Switch to Replay Mode', shortcut: '1', onSelect: () => setMode('replay') },
      { id: 'mode-inspect', group: 'Modes', label: 'Switch to Inspect Mode', shortcut: '2', onSelect: () => setMode('inspect') },
      { id: 'mode-compare', group: 'Modes', label: 'Switch to Compare Mode', shortcut: '3', onSelect: () => setMode('compare') },
      { id: 'cam-ego', group: 'Camera', label: 'Real EgoCam View (Exact K)', shortcut: 'E', onSelect: () => setCameraPreset('egocam') },
      { id: 'cam-orbit', group: 'Camera', label: 'Free 3D Orbit Camera', onSelect: () => setCameraPreset('orbit') },
      { id: 'cam-follow', group: 'Camera', label: 'Object Follow Camera', onSelect: () => setCameraPreset('follow') },
      { id: 'layer-contacts', group: 'Overlays', label: 'Toggle Contacts & Normals', onSelect: () => toggleLayer('contacts') },
      { id: 'layer-collision', group: 'Overlays', label: 'Toggle Collision Wireframe', onSelect: () => toggleLayer('collisionMesh') },
      { id: 'layer-rollout', group: 'Overlays', label: 'Toggle Simulation Rollout', onSelect: () => toggleLayer('simRollout') },
      { id: 'action-open', group: 'Dataset', label: 'Open Local .h2s or result/ Folder', onSelect: () => void handleImportDirectory() },
      { id: 'action-sample', group: 'Dataset', label: 'Reload Built-in Sample Pack', onSelect: () => void loadSample() },
      { id: 'action-snap', group: 'Export', label: 'Capture PNG Snapshot', onSelect: requestSnapshot },
    ],
    [handleImportDirectory, loadSample, requestSnapshot, setCameraPreset, setMode, toggleLayer],
  );

  const renderViewport = () => {
    if (!dataset) {
      return (
        <div className="flex h-full w-full items-center justify-center bg-[#0E1013] text-xs text-slate-400">
          {loadingStatus}
        </div>
      );
    }

    if (mode !== 'compare') {
      return <SceneViewport dataset={dataset} />;
    }

    const leftIsVideo = compare.leftSource === 'video';
    const rightIsVideo = compare.rightSource === 'video';
    const left3D = compare.leftSource === 'video' ? undefined : compare.leftSource;
    const right3D = compare.rightSource === 'video' ? undefined : compare.rightSource;

    if (compare.layout === 'side-by-side') {
      return (
        <div className="grid h-full w-full grid-cols-2 divide-x divide-white/[0.1]">
          <div className="relative h-full w-full overflow-hidden">
            {leftIsVideo ? (
              <VideoSourcePane dataset={dataset} showReprojection2D={layers.reprojection2D} />
            ) : (
              <SceneViewport dataset={dataset} overrideSource={left3D} />
            )}
            <span className="pointer-events-none absolute top-3 left-3 rounded bg-[#0E1013]/80 px-2 py-0.5 font-mono text-[10px] text-slate-200 ring-1 ring-white/10">
              {compare.leftSource}
            </span>
          </div>
          <div className="relative h-full w-full overflow-hidden">
            {rightIsVideo ? (
              <VideoSourcePane dataset={dataset} showReprojection2D={layers.reprojection2D} />
            ) : (
              <SceneViewport dataset={dataset} overrideSource={right3D} />
            )}
            <span className="pointer-events-none absolute top-3 right-3 rounded bg-[#0E1013]/80 px-2 py-0.5 font-mono text-[10px] text-sky-200 ring-1 ring-sky-400/20">
              {compare.rightSource}
            </span>
          </div>
        </div>
      );
    }

    if (compare.layout === 'onion') {
      return (
        <div className="relative h-full w-full overflow-hidden">
          <div className="absolute inset-0">
            {leftIsVideo ? (
              <VideoSourcePane dataset={dataset} showReprojection2D={layers.reprojection2D} />
            ) : (
              <SceneViewport dataset={dataset} overrideSource={left3D} />
            )}
          </div>
          <div className="absolute inset-0" style={{ opacity: compare.onionOpacity }}>
            {rightIsVideo ? (
              <VideoSourcePane dataset={dataset} showReprojection2D={layers.reprojection2D} />
            ) : (
              <SceneViewport dataset={dataset} overrideSource={right3D} />
            )}
          </div>
        </div>
      );
    }

    // Default: Split Wipe Slider
    return (
      <div className="relative h-full w-full overflow-hidden">
        <div className="absolute inset-0">
          {rightIsVideo ? (
            <VideoSourcePane dataset={dataset} showReprojection2D={layers.reprojection2D} />
          ) : (
            <SceneViewport dataset={dataset} overrideSource={right3D} />
          )}
        </div>
        <div
          className="absolute inset-0"
          style={{
            clipPath: `inset(0 ${(1 - compare.splitPosition) * 100}% 0 0)`,
          }}
        >
          {leftIsVideo ? (
            <VideoSourcePane dataset={dataset} showReprojection2D={layers.reprojection2D} />
          ) : (
            <SceneViewport dataset={dataset} overrideSource={left3D} />
          )}
        </div>
        <CompareSplitHandle
          splitPosition={compare.splitPosition}
          onChange={(splitPosition) => setCompareConfig({ splitPosition })}
          leftLabel={compare.leftSource}
          rightLabel={compare.rightSource}
        />
      </div>
    );
  };

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden bg-[#0E1013] text-slate-100 select-none"
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragActive(false);
      }}
      onDrop={(e) => void handleDrop(e)}
    >
      <AgentBridge />
      <TopToolbar onImportDirectory={() => void handleImportDirectory()} onResetSample={() => void loadSample()} />

      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        <main className="relative min-w-0 flex-1 overflow-hidden">
          {renderViewport()}

          {/* Subtle status banners only when fallback/error/loading occurs */}
          {isLoading && (
            <div className="pointer-events-none absolute bottom-4 left-4 z-30 rounded-md border border-white/10 bg-[#12151B]/90 px-3 py-1.5 text-xs text-slate-200 shadow-lg backdrop-blur">
              {loadingStatus}
            </div>
          )}

          {errorMessage && (
            <div className="absolute top-3 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-md border border-rose-500/40 bg-rose-950/90 px-3 py-1.5 text-xs text-rose-200 shadow-lg">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              <span>{errorMessage}</span>
              <button
                type="button"
                onClick={() => setError(null)}
                className="ml-2 rounded px-1.5 py-0.5 text-[10px] hover:bg-rose-800/60"
              >
                Dismiss
              </button>
            </div>
          )}

          {renderer.fallbackReason && !errorMessage && (
            <div className="pointer-events-none absolute bottom-3 left-3 z-20 rounded bg-[#12151B]/80 px-2 py-1 font-mono text-[10px] text-amber-300/90 ring-1 ring-amber-400/20">
              {renderer.fallbackReason}
            </div>
          )}

          {dragActive && (
            <div className="pointer-events-none absolute inset-3 z-40 flex flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed border-sky-400/70 bg-sky-950/50 backdrop-blur-sm">
              <Upload className="h-8 w-8 text-sky-300" />
              <div className="text-sm font-medium text-sky-100">
                Drop a .h2s Scene Dataset, legacy result/ folder, .spz, .ply, or .glb
              </div>
            </div>
          )}
        </main>

        <InspectorDrawer />
      </div>

      {dataset && <PlaybackTimeline dataset={dataset} />}

      <StudioCommandMenu
        open={commandMenuOpen}
        onOpenChange={setCommandMenuOpen}
        actions={commandActions}
      />
    </div>
  );
}

export default App;
