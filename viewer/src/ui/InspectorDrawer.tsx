import React, { useEffect, useState } from 'react';
import { studioPlayback } from '../engine/PlaybackController';
import { useUIStore } from '../state/uiStore';
import {
  TRACKING_STATUS_COLORS,
  type CompareLayout,
  type CompareSource,
  type FrameDiagnosticsSnapshot,
  type HandShadingMode,
} from '../types/dataset';
import { StudioSelect, StudioSwitch } from './primitives';

const HAND_SHADING_OPTIONS: { value: HandShadingMode; label: string }[] = [
  { value: 'skin', label: 'Physical Skin (Opaque)' },
  { value: 'translucent', label: 'Translucent Inspect' },
  { value: 'wireframe', label: 'Wireframe' },
  { value: 'heatmap', label: 'Contact Heatmap' },
];

const COMPARE_LAYOUT_OPTIONS: { value: CompareLayout; label: string }[] = [
  { value: 'split', label: 'Split Wipe Slider' },
  { value: 'side-by-side', label: 'Side-by-Side (2x1)' },
  { value: 'onion', label: 'Onion Skin Blend' },
];

const COMPARE_SOURCE_OPTIONS: { value: CompareSource; label: string }[] = [
  { value: 'video', label: 'Source RGB Video' },
  { value: '3dgs-pbr', label: '3DGS + PBR Mesh' },
  { value: 'visual-mesh', label: 'Static Visual Mesh' },
  { value: 'collision-mesh', label: 'Collision Wireframe' },
  { value: 'object-3dgs', label: 'Object as 3DGS' },
  { value: 'sim-rollout', label: 'Sim Policy Rollout' },
];

export function InspectorDrawer() {
  const inspectorOpen = useUIStore((s) => s.inspectorOpen);
  const mode = useUIStore((s) => s.mode);
  const layers = useUIStore((s) => s.layers);
  const handShading = useUIStore((s) => s.handShading);
  const splatOpacity = useUIStore((s) => s.splatOpacity);
  const splatPointScale = useUIStore((s) => s.splatPointScale);
  const compare = useUIStore((s) => s.compare);
  const renderer = useUIStore((s) => s.renderer);
  const dataset = useUIStore((s) => s.dataset);

  const toggleLayer = useUIStore((s) => s.toggleLayer);
  const setHandShading = useUIStore((s) => s.setHandShading);
  const setSplatOpacity = useUIStore((s) => s.setSplatOpacity);
  const setSplatPointScale = useUIStore((s) => s.setSplatPointScale);
  const setCompareConfig = useUIStore((s) => s.setCompareConfig);

  // Throttled 8Hz live frame telemetry (never updates at 60fps!)
  const [diag, setDiag] = useState<FrameDiagnosticsSnapshot>(() =>
    studioPlayback.getDiagnosticsAt(0),
  );

  useEffect(() => {
    if (!inspectorOpen) return;
    let lastUpdate = 0;
    const unsub = studioPlayback.subscribe((_f, idx) => {
      const now = performance.now();
      if (now - lastUpdate < 120) return;
      lastUpdate = now;
      setDiag(studioPlayback.getDiagnosticsAt(idx));
    });
    setDiag(studioPlayback.getDiagnosticsAt(studioPlayback.currentFrame));
    return unsub;
  }, [inspectorOpen, dataset]);

  if (!inspectorOpen) return null;

  const statusColor = TRACKING_STATUS_COLORS[diag.status] ?? '#94A3B8';

  return (
    <aside className="z-10 flex h-full w-[308px] shrink-0 flex-col overflow-y-auto border-l border-white/[0.08] bg-[#12151B]/95 text-slate-200">
      {/* Live Frame Telemetry */}
      <section className="border-b border-white/[0.07] p-3.5">
        <div className="mb-2 flex items-center justify-between">
          <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Frame Telemetry
          </h2>
          <span
            className="inline-flex items-center gap-1.5 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold"
            style={{
              backgroundColor: `${statusColor}22`,
              color: statusColor,
            }}
          >
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ backgroundColor: statusColor }}
            />
            {diag.status}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
          <div className="rounded-md bg-white/[0.03] p-2">
            <div className="text-[10px] text-slate-500">Reproj Error</div>
            <div className="text-slate-100">{Number.isFinite(diag.reprojectionErrorPx) ? diag.reprojectionErrorPx.toFixed(2) + ' px' : '—'}</div>
          </div>
          <div className="rounded-md bg-white/[0.03] p-2">
            <div className="text-[10px] text-slate-500">Contacts</div>
            <div className="text-slate-100">{diag.activeContacts} active</div>
          </div>
          <div className="rounded-md bg-white/[0.03] p-2">
            <div className="text-[10px] text-slate-500">Contact Gap</div>
            <div className="text-emerald-300">{diag.contactGapMm.toFixed(2)} mm</div>
          </div>
          <div className="rounded-md bg-white/[0.03] p-2">
            <div className="text-[10px] text-slate-500">Max Penetration</div>
            <div className={diag.penetrationMm > 4.0 ? 'text-rose-400' : 'text-slate-100'}>
              {diag.penetrationMm.toFixed(2)} mm
            </div>
          </div>
        </div>
      </section>

      {/* Compare Controls (shown in Compare mode) */}
      {mode === 'compare' && (
        <section className="space-y-2.5 border-b border-white/[0.07] p-3.5">
          <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Compare Setup
          </h2>
          <div className="space-y-1.5">
            <label className="block text-[11px] text-slate-400">Layout</label>
            <StudioSelect
              value={compare.layout}
              onValueChange={(layout) => setCompareConfig({ layout })}
              options={COMPARE_LAYOUT_OPTIONS}
              ariaLabel="Compare Layout"
              className="w-full"
            />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">Left / Base</label>
              <StudioSelect
                value={compare.leftSource}
                onValueChange={(leftSource) => setCompareConfig({ leftSource })}
                options={COMPARE_SOURCE_OPTIONS}
                ariaLabel="Left Compare Source"
                className="w-full"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">Right / Top</label>
              <StudioSelect
                value={compare.rightSource}
                onValueChange={(rightSource) => setCompareConfig({ rightSource })}
                options={COMPARE_SOURCE_OPTIONS}
                ariaLabel="Right Compare Source"
                className="w-full"
              />
            </div>
          </div>
          {compare.layout === 'onion' && (
            <div className="space-y-1">
              <div className="flex justify-between text-[11px] text-slate-400">
                <span>Blend Opacity</span>
                <span className="font-mono">{Math.round(compare.onionOpacity * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={compare.onionOpacity}
                onChange={(e) => setCompareConfig({ onionOpacity: Number(e.target.value) })}
                className="w-full accent-sky-400"
              />
            </div>
          )}
          <StudioSwitch
            checked={compare.matchVideoTone}
            onCheckedChange={(matchVideoTone) => setCompareConfig({ matchVideoTone })}
            label="Match Video Tone"
            description="Disable ACES tone mapping for 1:1 RGB comparison"
          />
          <StudioSwitch
            checked={layers.reprojection2D}
            onCheckedChange={() => toggleLayer('reprojection2D')}
            label="2D Reprojection Overlay"
            description="Draw pinhole-projected silhouette over video"
          />
        </section>
      )}

      {/* Scene Layers */}
      <section className="border-b border-white/[0.07] p-3.5">
        <h2 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Scene Layers
        </h2>
        <StudioSwitch
          checked={layers.staticGaussians}
          onCheckedChange={() => toggleLayer('staticGaussians')}
          label="Static 3DGS"
          badge={
            dataset?.staticSplats
              ? `${(dataset.staticSplats.count / 1000).toFixed(1)}k`
              : undefined
          }
        />
        <StudioSwitch
          checked={layers.shadowCatcher}
          onCheckedChange={() => toggleLayer('shadowCatcher')}
          label="Contact Shadow Catcher"
        />
        <StudioSwitch
          checked={layers.visualMesh}
          onCheckedChange={() => toggleLayer('visualMesh')}
          label="Static Visual Mesh"
        />
        <StudioSwitch
          checked={layers.collisionMesh}
          onCheckedChange={() => toggleLayer('collisionMesh')}
          label="Collision Wireframe"
        />
        <StudioSwitch
          checked={layers.dynamicObject}
          onCheckedChange={() => toggleLayer('dynamicObject')}
          label="Dynamic Object"
          badge={layers.objectAsGaussians ? '3DGS' : 'PBR GLB'}
        />
        <StudioSwitch
          checked={layers.objectAsGaussians}
          onCheckedChange={() => toggleLayer('objectAsGaussians')}
          label="Object as 3DGS"
          disabled={!dataset?.objectSplats}
          description="Compare GenIA splats vs PBR GLB"
        />
        <StudioSwitch
          checked={layers.hands}
          onCheckedChange={() => toggleLayer('hands')}
          label="MANO Hands"
        />
        <div className="mt-1.5 mb-2">
          <StudioSelect
            value={handShading}
            onValueChange={setHandShading}
            options={HAND_SHADING_OPTIONS}
            ariaLabel="Hand Material Mode"
            className="w-full"
          />
        </div>
      </section>

      {/* Diagnostic Overlays */}
      <section className="border-b border-white/[0.07] p-3.5">
        <h2 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Inspect Overlays
        </h2>
        <StudioSwitch
          checked={layers.contacts}
          onCheckedChange={() => toggleLayer('contacts')}
          label="Contacts & Normals"
        />
        <StudioSwitch
          checked={layers.trajectories}
          onCheckedChange={() => toggleLayer('trajectories')}
          label="Status Trajectory Ribbon"
        />
        <StudioSwitch
          checked={layers.cameraFrustum}
          onCheckedChange={() => toggleLayer('cameraFrustum')}
          label="Camera Path & Frustum"
        />
        <StudioSwitch
          checked={layers.depthPointCloud}
          onCheckedChange={() => toggleLayer('depthPointCloud')}
          label="Depth Point Cloud"
          disabled={!dataset?.trajectories.depthPoints}
        />
        <StudioSwitch
          checked={layers.simRollout}
          onCheckedChange={() => toggleLayer('simRollout')}
          label="Simulation Rollout"
          disabled={!dataset?.trajectories.rollouts.length}
        />
      </section>

      {/* Splat & Dataset Provenance */}
      <section className="space-y-2.5 p-3.5 text-[11px]">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          3DGS & Quality Audit
        </h2>
        <div className="space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>Splat Opacity</span>
            <span className="font-mono">{splatOpacity.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={1}
            step={0.05}
            value={splatOpacity}
            onChange={(e) => setSplatOpacity(Number(e.target.value))}
            className="w-full accent-sky-400"
          />
        </div>
        <div className="space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>WebGPU Splat Scale</span>
            <span className="font-mono">{splatPointScale.toFixed(2)}x</span>
          </div>
          <input
            type="range"
            min={0.4}
            max={2.0}
            step={0.05}
            value={splatPointScale}
            onChange={(e) => setSplatPointScale(Number(e.target.value))}
            className="w-full accent-sky-400"
          />
        </div>

        {dataset && (
          <div className="space-y-1 rounded-md border border-white/[0.06] bg-white/[0.02] p-2.5 font-mono text-[10px] text-slate-400">
            <div className="flex justify-between">
              <span>Renderer</span>
              <span className="text-sky-300">{renderer.adapterName ?? renderer.active}</span>
            </div>
            <div className="flex justify-between">
              <span>Intrinsics</span>
              <span>
                {dataset.intrinsics.width}x{dataset.intrinsics.height} f={dataset.intrinsics.fx.toFixed(0)}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Mean Reproj</span>
              <span>{Number.isFinite(dataset.quality.reprojectionErrorMeanPx) ? dataset.quality.reprojectionErrorMeanPx.toFixed(2) + ' px' : '—'}</span>
            </div>
            <div className="flex justify-between">
              <span>Observed Ratio</span>
              <span>{(dataset.quality.observedRatio * 100).toFixed(0)}%</span>
            </div>
            {dataset.quality.psnrDb !== undefined && (
              <div className="flex justify-between">
                <span>Static PSNR</span>
                <span>{dataset.quality.psnrDb.toFixed(1)} dB</span>
              </div>
            )}
            <div className="flex justify-between">
              <span>Gravity / SH</span>
              <span
                className={
                  dataset.quality.gravityAligned ? 'text-emerald-400' : 'text-amber-400'
                }
              >
                {dataset.quality.gravityAligned ? 'Aligned (Z-up)' : 'Unaligned'}
              </span>
            </div>
          </div>
        )}
      </section>
    </aside>
  );
}
