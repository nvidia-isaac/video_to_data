import React from 'react';
import {
  Camera,
  Columns2,
  Cpu,
  Eye,
  FolderOpen,
  PanelRight,
  Play,
  ScanSearch,
  Search,
  Sparkles,
} from 'lucide-react';
import { useUIStore } from '../state/uiStore';
import type { CameraPreset, StudioMode } from '../types/dataset';
import { StudioSelect, StudioTabs, StudioTooltipButton } from './primitives';

interface TopToolbarProps {
  onImportDirectory: () => void;
  onResetSample: () => void;
}

const MODE_ITEMS: { value: StudioMode; label: string; icon: React.ReactNode }[] = [
  { value: 'replay', label: 'Replay', icon: <Play className="h-3.5 w-3.5" /> },
  { value: 'inspect', label: 'Inspect', icon: <ScanSearch className="h-3.5 w-3.5" /> },
  { value: 'compare', label: 'Compare', icon: <Columns2 className="h-3.5 w-3.5" /> },
];

const CAMERA_OPTIONS: { value: CameraPreset; label: string; hint: string }[] = [
  { value: 'orbit', label: 'Orbit', hint: 'Free 3D orbit' },
  { value: 'egocam', label: 'EgoCam', hint: 'Exact real camera K' },
  { value: 'follow', label: 'Follow', hint: 'Object chase' },
];

export function TopToolbar({ onImportDirectory, onResetSample }: TopToolbarProps) {
  const mode = useUIStore((s) => s.mode);
  const cameraPreset = useUIStore((s) => s.cameraPreset);
  const inspectorOpen = useUIStore((s) => s.inspectorOpen);
  const renderer = useUIStore((s) => s.renderer);
  const dataset = useUIStore((s) => s.dataset);

  const setMode = useUIStore((s) => s.setMode);
  const setCameraPreset = useUIStore((s) => s.setCameraPreset);
  const toggleInspector = useUIStore((s) => s.toggleInspector);
  const setCommandMenuOpen = useUIStore((s) => s.setCommandMenuOpen);
  const requestSnapshot = useUIStore((s) => s.requestSnapshot);

  return (
    <header className="z-20 flex h-11 shrink-0 items-center justify-between gap-3 border-b border-white/[0.08] bg-[#12151B]/92 px-3 backdrop-blur-md">
      {/* Left: Brand + Scene Identity + Local Import */}
      <div className="flex min-w-0 items-center gap-2.5">
        <button
          type="button"
          onClick={onResetSample}
          className="flex items-center gap-2 rounded-md px-1.5 py-1 text-left hover:bg-white/[0.05]"
          title="Load built-in Sample Pack"
        >
          <span className="flex h-6 w-6 items-center justify-center rounded-md bg-sky-500/20 text-sky-400 ring-1 ring-sky-400/30">
            <Sparkles className="h-3.5 w-3.5" />
          </span>
          <span className="text-xs font-semibold tracking-tight text-slate-100">
            Human2Sim
          </span>
        </button>

        <span className="text-white/15">/</span>

        <div className="flex min-w-0 items-center gap-2">
          <span className="max-w-[200px] truncate text-xs font-medium text-slate-300">
            {dataset?.name ?? 'Loading...'}
          </span>
          {dataset && (
            <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
              {dataset.sourceKind === 'dataset-v2'
                ? 'v2 .h2s'
                : dataset.sourceKind === 'legacy-bundle'
                  ? 'legacy'
                  : 'sample'}
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onImportDirectory}
          className="ml-1 inline-flex items-center gap-1.5 rounded-md border border-white/[0.1] bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:bg-white/[0.09]"
        >
          <FolderOpen className="h-3.5 w-3.5 text-sky-400" />
          Open Folder
        </button>
      </div>

      {/* Center: Studio Mode Switcher */}
      <StudioTabs
        value={mode}
        onValueChange={setMode}
        items={MODE_ITEMS}
        ariaLabel="Studio Mode"
        size="sm"
      />

      {/* Right: Camera, Renderer, Snapshot, Command, Inspector */}
      <div className="flex items-center gap-2">
        <div className="flex items-center gap-1.5">
          <Eye className="h-3.5 w-3.5 text-slate-400" />
          <StudioSelect
            value={cameraPreset}
            onValueChange={setCameraPreset}
            options={CAMERA_OPTIONS}
            ariaLabel="Camera Preset"
            className="w-[104px]"
          />
        </div>

        <div className="hidden items-center gap-1.5 rounded-md border border-emerald-500/20 bg-emerald-500/10 px-2 py-1 font-mono text-[10px] font-medium text-emerald-300 md:flex">
          <Cpu className="h-3 w-3" />
          <span>{renderer.adapterName ?? 'Spark 2.4 (GPU + WASM)'}</span>
        </div>

        <StudioTooltipButton
          label="Capture PNG Snapshot"
          onClick={requestSnapshot}
        >
          <Camera className="h-3.5 w-3.5" />
        </StudioTooltipButton>

        <StudioTooltipButton
          label="Command Palette (Cmd/Ctrl+K)"
          onClick={() => setCommandMenuOpen(true)}
        >
          <Search className="h-3.5 w-3.5" />
        </StudioTooltipButton>

        <StudioTooltipButton
          label="Toggle Inspector Drawer"
          active={inspectorOpen}
          onClick={toggleInspector}
        >
          <PanelRight className="h-3.5 w-3.5" />
        </StudioTooltipButton>
      </div>
    </header>
  );
}
