import * as THREE from 'three';
import {
  TRACKING_STATUS_NAMES,
  type FrameDiagnosticsSnapshot,
  type TrajectoryBuffers,
  type TrackingStatusCode,
  type TrackingStatusName,
} from '../types/dataset';

export type FrameTickListener = (frameFloat: number, frameIdx: number) => void;

/**
 * Imperative high-frequency 60fps playback controller.
 *
 * CRITICAL PERFORMANCE INVARIANT:
 * - Never calls React `setState` per frame.
 * - R3F components read interpolated matrices/joints inside `useFrame()` into caller-provided
 *   pre-allocated Three.js objects / TypedArrays with ZERO heap allocations per frame.
 * - UI widgets (like the Canvas PlaybackTimeline and throttled Diagnostics bar) subscribe
 *   imperatively via `subscribe()` and draw directly to Canvas / DOM refs.
 */
export class PlaybackController {
  private buffers: TrajectoryBuffers | null = null;
  private frameFloat = 0;
  private playing = true;
  private speed = 1.0;
  private loop = true;
  private listeners = new Set<FrameTickListener>();

  // Video sync state
  private videoEl: HTMLVideoElement | null = null;
  private rvfcHandle: number | null = null;

  // Pre-allocated scratch math objects (zero GC in hot loop)
  private readonly _m0 = new THREE.Matrix4();
  private readonly _m1 = new THREE.Matrix4();
  private readonly _p0 = new THREE.Vector3();
  private readonly _p1 = new THREE.Vector3();
  private readonly _q0 = new THREE.Quaternion();
  private readonly _q1 = new THREE.Quaternion();
  private readonly _s0 = new THREE.Vector3();
  private readonly _s1 = new THREE.Vector3();

  loadTrajectories(buffers: TrajectoryBuffers): void {
    this.buffers = buffers;
    this.frameFloat = 0;
    this.notify();
  }

  getBuffers(): TrajectoryBuffers | null {
    return this.buffers;
  }

  get numFrames(): number {
    return this.buffers?.numFrames ?? 0;
  }

  get fps(): number {
    return this.buffers?.fps ?? 30;
  }

  get currentFrameFloat(): number {
    return this.frameFloat;
  }

  get currentFrame(): number {
    if (!this.buffers || this.buffers.numFrames === 0) return 0;
    return Math.min(this.buffers.numFrames - 1, Math.max(0, Math.floor(this.frameFloat)));
  }

  get isPlaying(): boolean {
    return this.playing;
  }

  setPlaying(playing: boolean): void {
    this.playing = playing;
    if (this.videoEl) {
      if (playing) {
        this.videoEl.playbackRate = this.speed;
        void this.videoEl.play().catch(() => {});
      } else {
        this.videoEl.pause();
      }
    }
  }

  setSpeed(speed: number): void {
    this.speed = Math.max(0.05, Math.min(4.0, speed));
    if (this.videoEl) {
      this.videoEl.playbackRate = this.speed;
    }
  }

  setLoop(loop: boolean): void {
    this.loop = loop;
    if (this.videoEl) {
      this.videoEl.loop = loop;
    }
  }

  seekFrame(frame: number): void {
    if (!this.buffers || this.buffers.numFrames === 0) return;
    const maxF = Math.max(0, this.buffers.numFrames - 1);
    this.frameFloat = Math.min(maxF, Math.max(0, frame));
    if (this.videoEl && Number.isFinite(this.videoEl.duration)) {
      const targetTime = this.frameFloat / this.buffers.fps;
      if (Math.abs(this.videoEl.currentTime - targetTime) > 0.015) {
        this.videoEl.currentTime = Math.min(this.videoEl.duration, Math.max(0, targetTime));
      }
    }
    this.notify();
  }

  stepFrame(delta: number): void {
    this.seekFrame(Math.round(this.frameFloat) + delta);
  }

  /**
   * Called once per animation frame from R3F's master `useFrame`.
   */
  advance(deltaSec: number): void {
    if (!this.buffers || this.buffers.numFrames <= 1) return;
    if (!this.playing) return;

    // If a playing video element is attached and driving time, sync gently to it
    if (this.videoEl && !this.videoEl.paused && this.videoEl.readyState >= 2) {
      const videoFrame = this.videoEl.currentTime * this.buffers.fps;
      const maxF = this.buffers.numFrames - 1;
      this.frameFloat = Math.min(maxF, Math.max(0, videoFrame));
      this.notify();
      return;
    }

    const clampedDt = Math.min(0.1, Math.max(0, deltaSec));
    const maxF = this.buffers.numFrames - 1;
    let next = this.frameFloat + clampedDt * this.buffers.fps * this.speed;
    if (next > maxF) {
      next = this.loop ? next % (maxF + 1) : maxF;
    }
    this.frameFloat = next;
    this.notify();
  }

  subscribe(listener: FrameTickListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private notify(): void {
    const idx = this.currentFrame;
    for (const fn of this.listeners) {
      fn(this.frameFloat, idx);
    }
  }

  attachVideoElement(video: HTMLVideoElement | null): void {
    if (this.videoEl && this.rvfcHandle !== null && 'cancelVideoFrameCallback' in this.videoEl) {
      (
        this.videoEl as HTMLVideoElement & {
          cancelVideoFrameCallback: (id: number) => void;
        }
      ).cancelVideoFrameCallback(this.rvfcHandle);
      this.rvfcHandle = null;
    }

    this.videoEl = video;
    if (!video) return;

    video.loop = this.loop;
    video.playbackRate = this.speed;
    if (this.buffers) {
      video.currentTime = this.frameFloat / this.buffers.fps;
    }

    if ('requestVideoFrameCallback' in video) {
      const v = video as HTMLVideoElement & {
        requestVideoFrameCallback: (
          cb: (now: number, meta: { mediaTime: number }) => void,
        ) => number;
      };
      const onVideoFrame = (_now: number, meta: { mediaTime: number }) => {
        if (this.videoEl !== video) return;
        if (this.buffers && this.playing) {
          const maxF = Math.max(0, this.buffers.numFrames - 1);
          this.frameFloat = Math.min(maxF, Math.max(0, meta.mediaTime * this.buffers.fps));
          this.notify();
        }
        this.rvfcHandle = v.requestVideoFrameCallback(onVideoFrame);
      };
      this.rvfcHandle = v.requestVideoFrameCallback(onVideoFrame);
    }
  }

  /**
   * Zero-allocation SLERP + LERP matrix interpolation between frame floor(f) and ceil(f).
   */
  sampleMatrix(
    matrices: Float32Array,
    frameFloat: number,
    out: THREE.Matrix4,
    validMask?: Uint8Array,
  ): boolean {
    const n = matrices.length >> 4;
    if (n === 0) {
      out.identity();
      return false;
    }
    const clamped = Math.min(n - 1, Math.max(0, frameFloat));
    const i0 = Math.floor(clamped);
    const i1 = Math.min(n - 1, i0 + 1);
    const alpha = clamped - i0;

    if (validMask && validMask[i0] === 0 && validMask[i1] === 0) {
      return false;
    }

    this._m0.fromArray(matrices, i0 * 16);
    if (alpha < 1e-4 || i0 === i1 || (validMask && validMask[i1] === 0)) {
      out.copy(this._m0);
      return validMask ? validMask[i0] !== 0 : true;
    }
    if (validMask && validMask[i0] === 0) {
      out.fromArray(matrices, i1 * 16);
      return true;
    }

    this._m1.fromArray(matrices, i1 * 16);
    this._m0.decompose(this._p0, this._q0, this._s0);
    this._m1.decompose(this._p1, this._q1, this._s1);

    this._p0.lerp(this._p1, alpha);
    this._q0.slerp(this._q1, alpha);
    this._s0.lerp(this._s1, alpha);
    out.compose(this._p0, this._q0, this._s0);
    return true;
  }

  sampleCameraMatrix(out: THREE.Matrix4, frameFloat = this.frameFloat): boolean {
    if (!this.buffers) return false;
    return this.sampleMatrix(this.buffers.cameraMatrices, frameFloat, out, this.buffers.cameraValid);
  }

  sampleObjectMatrix(out: THREE.Matrix4, frameFloat = this.frameFloat): boolean {
    if (!this.buffers) return false;
    return this.sampleMatrix(this.buffers.objectMatrices, frameFloat, out);
  }

  sampleHandWristMatrix(
    side: 'left' | 'right',
    out: THREE.Matrix4,
    frameFloat = this.frameFloat,
  ): boolean {
    if (!this.buffers) return false;
    const mats =
      side === 'left'
        ? this.buffers.leftHandWristMatrices
        : this.buffers.rightHandWristMatrices;
    const valid =
      side === 'left' ? this.buffers.leftHandValid : this.buffers.rightHandValid;
    return this.sampleMatrix(mats, frameFloat, out, valid);
  }

  /**
   * Zero-allocation linear interpolation of 21 hand joint positions (length 63 Float32Array).
   */
  sampleHandJoints(
    side: 'left' | 'right',
    out63: Float32Array,
    frameFloat = this.frameFloat,
  ): boolean {
    if (!this.buffers) return false;
    const src = side === 'left' ? this.buffers.leftHandJoints : this.buffers.rightHandJoints;
    const valid = side === 'left' ? this.buffers.leftHandValid : this.buffers.rightHandValid;
    const n = this.buffers.numFrames;
    if (n === 0 || src.length < 63) return false;

    const clamped = Math.min(n - 1, Math.max(0, frameFloat));
    const i0 = Math.floor(clamped);
    const i1 = Math.min(n - 1, i0 + 1);
    if (valid[i0] === 0 && valid[i1] === 0) return false;

    const alpha = clamped - i0;
    const o0 = i0 * 63;
    const o1 = i1 * 63;
    const useInterp = alpha >= 1e-4 && i0 !== i1 && valid[i0] !== 0 && valid[i1] !== 0;

    if (!useInterp) {
      const base = valid[i0] !== 0 ? o0 : o1;
      for (let k = 0; k < 63; k++) out63[k] = src[base + k];
      return true;
    }

    const inv = 1 - alpha;
    for (let k = 0; k < 63; k++) {
      out63[k] = src[o0 + k] * inv + src[o1 + k] * alpha;
    }
    return true;
  }

  sampleRolloutMatrix(
    rolloutId: string,
    out: THREE.Matrix4,
    frameFloat = this.frameFloat,
  ): boolean {
    if (!this.buffers) return false;
    const r = this.buffers.rollouts.find((item) => item.id === rolloutId);
    if (!r) return false;
    return this.sampleMatrix(r.objectMatrices, frameFloat, out, r.valid);
  }

  getObjectStatusCode(frameIdx = this.currentFrame): TrackingStatusCode {
    if (!this.buffers || this.buffers.numFrames === 0) return 5;
    const i = Math.min(this.buffers.numFrames - 1, Math.max(0, frameIdx));
    return this.buffers.objectStatus[i] as TrackingStatusCode;
  }

  getObjectStatusName(frameIdx = this.currentFrame): TrackingStatusName {
    const code = this.getObjectStatusCode(frameIdx);
    return TRACKING_STATUS_NAMES[code] ?? 'MISSING';
  }

  getDiagnosticsAt(frameIdx = this.currentFrame): FrameDiagnosticsSnapshot {
    if (!this.buffers || this.buffers.numFrames === 0) {
      return {
        frame: 0,
        timeSec: 0,
        status: 'MISSING',
        reprojectionErrorPx: 0,
        contactGapMm: 0,
        penetrationMm: 0,
        activeContacts: 0,
        leftHandVisible: false,
        rightHandVisible: false,
      };
    }
    const i = Math.min(this.buffers.numFrames - 1, Math.max(0, frameIdx));
    const contactFrame = this.buffers.contacts.frameIndex[i];
    return {
      frame: i,
      timeSec: i / this.buffers.fps,
      status: this.getObjectStatusName(i),
      reprojectionErrorPx: this.buffers.reprojectionErrorPx[i] ?? 0,
      contactGapMm: this.buffers.contacts.contactGapMmPerFrame[i] ?? 0,
      penetrationMm: this.buffers.contacts.penetrationMmPerFrame[i] ?? 0,
      activeContacts: contactFrame?.count ?? 0,
      leftHandVisible: this.buffers.leftHandValid[i] !== 0,
      rightHandVisible: this.buffers.rightHandValid[i] !== 0,
    };
  }
}

/** Singleton studio playback controller shared between R3F scene & UI overlays */
export const studioPlayback = new PlaybackController();
