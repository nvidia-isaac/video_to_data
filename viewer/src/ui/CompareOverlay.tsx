import React, { useEffect, useRef } from 'react';
import { studioPlayback } from '../engine/PlaybackController';
import { useUIStore } from '../state/uiStore';
import {
  TRACKING_STATUS_COLORS,
  TRACKING_STATUS_NAMES,
  type LoadedSceneDataset,
} from '../types/dataset';

interface VideoSourcePaneProps {
  dataset: LoadedSceneDataset;
  showReprojection2D: boolean;
}

/**
 * Synchronized source RGB video pane with exact 2D pinhole reprojection overlay
 * (or procedural camera-frame synthetic reference canvas when no MP4 is attached).
 */
export function VideoSourcePane({ dataset, showReprojection2D }: VideoSourcePaneProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!dataset.sourceVideoUrl || !videoRef.current) return;
    studioPlayback.attachVideoElement(videoRef.current);
    return () => {
      studioPlayback.attachVideoElement(null);
    };
  }, [dataset.sourceVideoUrl]);

  useEffect(() => {
    const draw = (_f: number, frameIdx: number) => {
      const canvas = overlayRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(64, Math.floor(rect.width));
      const h = Math.max(64, Math.floor(rect.height));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      // If no external MP4 video exists, draw clean camera grid reference backdrop
      if (!dataset.sourceVideoUrl) {
        ctx.fillStyle = '#0B0D11';
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = 'rgba(255,255,255,0.06)';
        ctx.lineWidth = 1;
        for (let gx = 1; gx < 6; gx++) {
          ctx.beginPath();
          ctx.moveTo((w * gx) / 6, 0);
          ctx.lineTo((w * gx) / 6, h);
          ctx.stroke();
        }
        for (let gy = 1; gy < 4; gy++) {
          ctx.beginPath();
          ctx.moveTo(0, (h * gy) / 4);
          ctx.lineTo(w, (h * gy) / 4);
          ctx.stroke();
        }
        ctx.fillStyle = 'rgba(148,163,184,0.75)';
        ctx.font = '11px ui-monospace, monospace';
        ctx.fillText(
          `Source RGB (Camera ${dataset.intrinsics.width}x${dataset.intrinsics.height} f=${dataset.intrinsics.fx.toFixed(0)})`,
          14,
          24,
        );
      }

      if (showReprojection2D) {
        const proj = dataset.trajectories.projectedObject2D;
        const u = proj[frameIdx * 3] ?? 0.5;
        const v = proj[frameIdx * 3 + 1] ?? 0.5;
        const rad = Math.max(18, (proj[frameIdx * 3 + 2] ?? 0.08) * Math.min(w, h));
        const cx = u * w;
        const cy = v * h;
        const status =
          TRACKING_STATUS_NAMES[dataset.trajectories.objectStatus[frameIdx]] ?? 'OBSERVED';
        const color = TRACKING_STATUS_COLORS[status];

        ctx.strokeStyle = color;
        ctx.lineWidth = 1.75;
        ctx.setLineDash(status === 'OBSERVED' ? [] : [5, 4]);
        ctx.strokeRect(cx - rad, cy - rad, rad * 2, rad * 2);
        ctx.setLineDash([]);

        // Crosshair
        ctx.beginPath();
        ctx.moveTo(cx - 8, cy);
        ctx.lineTo(cx + 8, cy);
        ctx.moveTo(cx, cy - 8);
        ctx.lineTo(cx, cy + 8);
        ctx.stroke();

        // Label badge
        const err = dataset.trajectories.reprojectionErrorPx[frameIdx];
        const tag = Number.isFinite(err) ? `${status} · ${err.toFixed(1)}px` : status;
        ctx.font = '10px ui-monospace, monospace';
        const tw = ctx.measureText(tag).width;
        ctx.fillStyle = 'rgba(14, 16, 19, 0.82)';
        ctx.fillRect(cx - rad, cy - rad - 18, tw + 10, 16);
        ctx.fillStyle = color;
        ctx.fillText(tag, cx - rad + 5, cy - rad - 6);
      }

      ctx.restore();
    };

    const unsub = studioPlayback.subscribe(draw);
    draw(studioPlayback.currentFrameFloat, studioPlayback.currentFrame);
    return unsub;
  }, [dataset, showReprojection2D]);

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#0B0D11]">
      {dataset.sourceVideoUrl && (
        <video
          ref={videoRef}
          src={dataset.sourceVideoUrl}
          muted
          playsInline
          className="h-full w-full object-contain"
        />
      )}
      <canvas
        ref={overlayRef}
        className="pointer-events-none absolute inset-0 h-full w-full"
      />
    </div>
  );
}

interface CompareDividerProps {
  splitPosition: number;
  onChange: (pos: number) => void;
  leftLabel: string;
  rightLabel: string;
}

export function CompareSplitHandle({
  splitPosition,
  onChange,
  leftLabel,
  rightLabel,
}: CompareDividerProps) {
  const draggingRef = useRef(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const updateFromClientX = (clientX: number) => {
    const parent = containerRef.current?.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    const frac = Math.max(0.05, Math.min(0.95, (clientX - rect.left) / Math.max(1, rect.width)));
    onChange(frac);
  };

  return (
    <div
      ref={containerRef}
      className="pointer-events-none absolute inset-0 z-20"
    >
      <div
        className="pointer-events-auto absolute top-0 bottom-0 w-0.5 cursor-ew-resize bg-sky-400/90 shadow-[0_0_12px_rgba(56,189,248,0.65)]"
        style={{ left: `${splitPosition * 100}%` }}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current) return;
          updateFromClientX(e.clientX);
        }}
        onPointerUp={(e) => {
          draggingRef.current = false;
          e.currentTarget.releasePointerCapture(e.pointerId);
        }}
      >
        <div className="absolute top-1/2 left-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-sky-300/70 bg-[#12151B]/95 text-[10px] font-bold text-sky-300 shadow-lg">
          ⇄
        </div>
      </div>

      <span className="absolute top-3 left-3 rounded bg-[#0E1013]/80 px-2 py-0.5 font-mono text-[10px] text-slate-200 ring-1 ring-white/10">
        {leftLabel}
      </span>
      <span className="absolute top-3 right-3 rounded bg-[#0E1013]/80 px-2 py-0.5 font-mono text-[10px] text-sky-200 ring-1 ring-sky-400/20">
        {rightLabel}
      </span>
    </div>
  );
}
