import React, { useCallback, useEffect, useRef } from 'react';
import { Pause, Play, Repeat, SkipBack, SkipForward } from 'lucide-react';
import { studioPlayback } from '../engine/PlaybackController';
import { useUIStore } from '../state/uiStore';
import {
  TRACKING_STATUS_COLORS,
  TRACKING_STATUS_NAMES,
  type LoadedSceneDataset,
} from '../types/dataset';

interface PlaybackTimelineProps {
  dataset: LoadedSceneDataset;
}

const SPEED_PRESETS = [0.25, 0.5, 1.0, 2.0];

/**
 * High-precision imperative Canvas timeline with PointerCapture scrubbing.
 *
 * - Draws multi-track diagnostics directly to Canvas2D (tracking status bands,
 *   active contact grasp intervals, penetration spikes, reprojection error curve,
 *   and playhead cursor) via `studioPlayback.subscribe()` — ZERO React re-renders during playback!
 */
export function PlaybackTimeline({ dataset }: PlaybackTimelineProps) {
  const mode = useUIStore((s) => s.mode);
  const playing = useUIStore((s) => s.playbackPlaying);
  const speed = useUIStore((s) => s.playbackSpeed);
  const loop = useUIStore((s) => s.playbackLoop);
  const setPlaybackPlaying = useUIStore((s) => s.setPlaybackPlaying);
  const setPlaybackSpeed = useUIStore((s) => s.setPlaybackSpeed);
  const setPlaybackLoop = useUIStore((s) => s.setPlaybackLoop);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const timeLabelRef = useRef<HTMLSpanElement>(null);
  const frameLabelRef = useRef<HTMLSpanElement>(null);
  const draggingRef = useRef(false);

  const { numFrames, fps } = dataset.trajectories;
  const showTracks = mode !== 'replay';
  const canvasHeight = showTracks ? 46 : 24;

  const drawTimeline = useCallback(
    (frameFloat: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(100, Math.floor(rect.width));
      const h = canvasHeight;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      // Base rail
      ctx.fillStyle = 'rgba(255,255,255,0.05)';
      ctx.fillRect(0, 0, w, h);

      const n = Math.max(1, numFrames);
      const { objectStatus, contacts, reprojectionErrorPx } = dataset.trajectories;

      if (showTracks) {
        // Track 1 (top 8px): Tracking status color band
        const segW = w / n;
        for (let i = 0; i < n; i++) {
          const name = TRACKING_STATUS_NAMES[objectStatus[i]] ?? 'MISSING';
          ctx.fillStyle = TRACKING_STATUS_COLORS[name];
          ctx.fillRect(i * segW, 3, Math.ceil(segW), 6);
        }

        // Track 2 (middle 8px): Contact grasp intervals & penetration spikes
        for (let i = 0; i < n; i++) {
          if (contacts.graspMask[i]) {
            ctx.fillStyle = 'rgba(56, 189, 248, 0.72)';
            ctx.fillRect(i * segW, 13, Math.ceil(segW), 6);
          }
          const pen = contacts.penetrationMmPerFrame[i] ?? 0;
          if (pen > 3.5) {
            ctx.fillStyle = '#EF4444';
            ctx.fillRect(i * segW, 12, Math.max(2, Math.ceil(segW)), 8);
          }
        }

        // Track 3 (bottom 20px): Reprojection error sparkline
        ctx.beginPath();
        ctx.strokeStyle = 'rgba(250, 204, 21, 0.8)';
        ctx.lineWidth = 1.2;
        for (let i = 0; i < n; i++) {
          const x = (i / Math.max(1, n - 1)) * w;
          if (!Number.isFinite(reprojectionErrorPx[i])) continue;
          const err = Math.min(10, reprojectionErrorPx[i]);
          const y = h - 3 - (err / 10) * 16;
          if (i === 0 || !Number.isFinite(reprojectionErrorPx[i - 1])) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      } else {
        // Minimal Replay rail + subtle contact markers
        const segW = w / n;
        for (let i = 0; i < n; i++) {
          if (contacts.graspMask[i]) {
            ctx.fillStyle = 'rgba(56, 189, 248, 0.35)';
            ctx.fillRect(i * segW, 9, Math.ceil(segW), 6);
          }
        }
        ctx.fillStyle = 'rgba(255,255,255,0.12)';
        ctx.fillRect(0, 11, w, 2);
      }

      // Progress fill & Playhead
      const frac = n > 1 ? frameFloat / (n - 1) : 0;
      const px = Math.max(0, Math.min(w, frac * w));
      if (!showTracks) {
        ctx.fillStyle = '#38BDF8';
        ctx.fillRect(0, 11, px, 2);
      }
      ctx.fillStyle = '#F8FAFC';
      ctx.fillRect(px - 1, 0, 2, h);

      ctx.restore();

      // Imperative DOM text updates (zero React state churn)
      const frameIdx = Math.min(n - 1, Math.max(0, Math.floor(frameFloat)));
      if (timeLabelRef.current) {
        const curSec = frameIdx / Math.max(1, fps);
        const totSec = Math.max(0, n - 1) / Math.max(1, fps);
        timeLabelRef.current.textContent = `${curSec.toFixed(2)}s / ${totSec.toFixed(2)}s`;
      }
      if (frameLabelRef.current) {
        frameLabelRef.current.textContent = `F${String(frameIdx).padStart(3, '0')} / ${n - 1}`;
      }
    },
    [canvasHeight, dataset.trajectories, fps, numFrames, showTracks],
  );

  useEffect(() => {
    const unsub = studioPlayback.subscribe((frameFloat) => {
      drawTimeline(frameFloat);
    });
    drawTimeline(studioPlayback.currentFrameFloat);
    const onResize = () => drawTimeline(studioPlayback.currentFrameFloat);
    window.addEventListener('resize', onResize);
    return () => {
      unsub();
      window.removeEventListener('resize', onResize);
    };
  }, [drawTimeline]);

  // Sync play/speed/loop into imperative controller
  useEffect(() => {
    studioPlayback.setPlaying(playing);
  }, [playing]);
  useEffect(() => {
    studioPlayback.setSpeed(speed);
  }, [speed]);
  useEffect(() => {
    studioPlayback.setLoop(loop);
  }, [loop]);

  const seekFromPointer = (clientX: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    studioPlayback.seekFrame(frac * Math.max(0, numFrames - 1));
  };

  const cycleSpeed = () => {
    const idx = SPEED_PRESETS.indexOf(speed);
    const next = SPEED_PRESETS[(idx + 1) % SPEED_PRESETS.length];
    setPlaybackSpeed(next);
  };

  return (
    <footer className="z-20 flex shrink-0 items-center gap-3 border-t border-white/[0.08] bg-[#12151B]/94 px-3 py-2 backdrop-blur-md">
      {/* Transport Controls */}
      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={() => {
            setPlaybackPlaying(false);
            studioPlayback.stepFrame(-1);
          }}
          className="rounded p-1.5 text-slate-300 hover:bg-white/[0.08]"
          title="Previous Frame (Left Arrow)"
        >
          <SkipBack className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={() => setPlaybackPlaying(!playing)}
          className="flex h-7 w-7 items-center justify-center rounded-md bg-sky-500/85 text-white hover:bg-sky-400"
          title="Play / Pause (Space)"
        >
          {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
        </button>

        <button
          type="button"
          onClick={() => {
            setPlaybackPlaying(false);
            studioPlayback.stepFrame(1);
          }}
          className="rounded p-1.5 text-slate-300 hover:bg-white/[0.08]"
          title="Next Frame (Right Arrow)"
        >
          <SkipForward className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Time Readout */}
      <span
        ref={timeLabelRef}
        className="w-[106px] shrink-0 font-mono text-[11px] text-slate-300"
      >
        0.00s / 0.00s
      </span>

      {/* Interactive Multi-Track Canvas Rail */}
      <div className="relative flex-1">
        <canvas
          ref={canvasRef}
          style={{ height: `${canvasHeight}px` }}
          className="block w-full cursor-ew-resize rounded-md border border-white/[0.08]"
          onPointerDown={(e) => {
            draggingRef.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            setPlaybackPlaying(false);
            seekFromPointer(e.clientX);
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) return;
            seekFromPointer(e.clientX);
          }}
          onPointerUp={(e) => {
            draggingRef.current = false;
            e.currentTarget.releasePointerCapture(e.pointerId);
          }}
        />
      </div>

      {/* Speed, Loop, Frame Readout */}
      <div className="flex shrink-0 items-center gap-2">
        <button
          type="button"
          onClick={cycleSpeed}
          className="rounded border border-white/[0.09] bg-white/[0.04] px-2 py-1 font-mono text-[11px] text-slate-200 hover:bg-white/[0.08]"
          title="Playback Speed"
        >
          {speed}x
        </button>

        <button
          type="button"
          onClick={() => setPlaybackLoop(!loop)}
          className={`rounded p-1.5 transition ${
            loop ? 'bg-sky-500/20 text-sky-300' : 'text-slate-500 hover:bg-white/[0.06]'
          }`}
          title="Toggle Loop"
        >
          <Repeat className="h-3.5 w-3.5" />
        </button>

        <span
          ref={frameLabelRef}
          className="w-[74px] text-right font-mono text-[11px] text-slate-400"
        >
          F000 / 0
        </span>
      </div>
    </footer>
  );
}
