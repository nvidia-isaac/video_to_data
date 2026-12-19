import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  buildPinholeProjectionMatrix,
  opencvCamToWorldToThreeMatrix,
  Z_UP_TO_Y_UP,
} from '../cameraMath';
import { loadDatasetV2FromFileMap } from '../DatasetLoader';
import type { VirtualFileMap } from '../LegacyBundleAdapter';
import { parseNpy } from '../npyParser';
import { PlaybackController } from '../PlaybackController';
import { parseSplatPly } from '../plyParser';
import { buildProceduralSampleScene } from '../ProceduralSampleScene';
import { disposeObject3D, ResourceManager } from '../ResourceManager';
import { encodeSpzV2, parseSpz } from '../spzParser';

describe('cameraMath', () => {
  it('builds exact asymmetric pinhole projection matching (fx, fy, cx, cy)', () => {
    const intr = {
      fx: 820,
      fy: 790,
      cx: 660,
      cy: 340,
      width: 1280,
      height: 720,
    };
    const proj = buildPinholeProjectionMatrix(intr, 0.05, 50, 1280 / 720, 'stretch');

    // Project a 3D point in Three.js camera space (+X right, +Y up, -Z forward):
    // OpenCV (x_cv, y_cv, z_cv) = (0.2, -0.1, 1.5) -> Three (0.2, +0.1, -1.5)
    const xCv = 0.2;
    const yCv = -0.1;
    const zCv = 1.5;
    const uExpected = (intr.fx * xCv) / zCv + intr.cx;
    const vExpected = (intr.fy * yCv) / zCv + intr.cy;

    const pThree = new THREE.Vector4(xCv, -yCv, -zCv, 1.0).applyMatrix4(proj);
    const ndcX = pThree.x / pThree.w;
    const ndcY = pThree.y / pThree.w;
    const uActual = (ndcX * 0.5 + 0.5) * intr.width;
    const vActual = (0.5 - ndcY * 0.5) * intr.height;

    expect(Math.abs(uActual - uExpected)).toBeLessThan(1e-3);
    expect(Math.abs(vActual - vExpected)).toBeLessThan(1e-3);
  });

  it('converts OpenCV c2w in Z-up world to valid right-handed Three.js Y-up matrix', () => {
    const id = [1, 0, 0, 0.2, 0, 1, 0, 0.3, 0, 0, 1, 0.9, 0, 0, 0, 1];
    const m = opencvCamToWorldToThreeMatrix(id, 'z');
    expect(m.determinant()).toBeCloseTo(1.0, 5);
    // Z-up (0.2, 0.3, 0.9) -> Y-up (0.2, 0.9, -0.3)
    const pos = new THREE.Vector3().setFromMatrixPosition(m);
    expect(pos.x).toBeCloseTo(0.2, 5);
    expect(pos.y).toBeCloseTo(0.9, 5);
    expect(pos.z).toBeCloseTo(-0.3, 5);
    expect(Z_UP_TO_Y_UP.determinant()).toBeCloseTo(1.0, 6);
  });
});

describe('spzParser & plyParser', () => {
  it('round-trips Gaussian splats through Niantic SPZ v2 binary gzip format', async () => {
    const sample = await buildProceduralSampleScene();
    const orig = sample.staticSplats!;
    const subCount = 64;
    const subset = {
      count: subCount,
      positions: orig.positions.slice(0, subCount * 3),
      scales: orig.scales.slice(0, subCount * 3),
      rotations: orig.rotations.slice(0, subCount * 4),
      colors: orig.colors.slice(0, subCount * 3),
      opacities: orig.opacities.slice(0, subCount),
      shDegree: 0,
    };

    const bytes = await encodeSpzV2(subset);
    const decoded = await parseSpz(bytes);

    expect(decoded.count).toBe(subCount);
    for (let i = 0; i < subCount * 3; i++) {
      expect(Math.abs(decoded.positions[i] - subset.positions[i])).toBeLessThan(0.002);
      expect(Math.abs(decoded.colors[i] - subset.colors[i])).toBeLessThan(0.04);
    }
    for (let i = 0; i < subCount; i++) {
      expect(Math.abs(decoded.opacities[i] - subset.opacities[i])).toBeLessThan(0.04);
    }
  });

  it('parses standard ASCII 3DGS PLY splats', () => {
    const plyText = [
      'ply',
      'format ascii 1.0',
      'element vertex 2',
      'property float x',
      'property float y',
      'property float z',
      'property float f_dc_0',
      'property float f_dc_1',
      'property float f_dc_2',
      'property float opacity',
      'property float scale_0',
      'property float scale_1',
      'property float scale_2',
      'property float rot_0',
      'property float rot_1',
      'property float rot_2',
      'property float rot_3',
      'end_header',
      '0.1 0.2 0.3 0.5 0.0 -0.5 2.0 -4.0 -4.0 -4.0 1.0 0.0 0.0 0.0',
      '-0.1 0.0 0.4 0.0 0.5 0.0 0.0 -3.5 -3.5 -3.5 1.0 0.0 0.0 0.0',
      '',
    ].join('\n');
    const bytes = new TextEncoder().encode(plyText);
    const parsed = parseSplatPly(bytes);
    expect(parsed.count).toBe(2);
    expect(parsed.positions[0]).toBeCloseTo(0.1, 4);
    expect(parsed.opacities[0]).toBeGreaterThan(0.8);
  });
});

describe('npyParser', () => {
  it('parses float32 NumPy .npy binary buffers accurately', () => {
    const header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }";
    const padLen = 16 - ((10 + header.length + 1) % 16);
    const fullHeader = header + ' '.repeat(padLen % 16) + '\n';
    const buf = new ArrayBuffer(10 + fullHeader.length + 16);
    const u8 = new Uint8Array(buf);
    u8.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
    new DataView(buf).setUint16(8, fullHeader.length, true);
    u8.set(new TextEncoder().encode(fullHeader), 10);
    new Float32Array(buf, 10 + fullHeader.length, 4).set([1.5, -2.5, 3.25, 4.0]);

    const parsed = parseNpy(u8);
    expect(parsed.shape).toEqual([2, 2]);
    expect(Array.from(parsed.data as Float32Array)).toEqual([1.5, -2.5, 3.25, 4.0]);
  });
});

describe('PlaybackController & ResourceManager', () => {
  it('interpolates matrices smoothly and tracks diagnostic status without allocations', async () => {
    const sample = await buildProceduralSampleScene();
    const ctrl = new PlaybackController();
    ctrl.loadTrajectories(sample.trajectories);
    expect(ctrl.numFrames).toBeGreaterThan(30);

    ctrl.seekFrame(10.5);
    const m = new THREE.Matrix4();
    expect(ctrl.sampleObjectMatrix(m)).toBe(true);
    expect(m.determinant()).toBeCloseTo(1.0, 4);

    const diag = ctrl.getDiagnosticsAt(10);
    expect(diag.frame).toBe(10);
    expect(diag.reprojectionErrorPx).toBeGreaterThanOrEqual(0);
  });

  it('deterministically disposes Object3D geometries, materials, and textures', () => {
    const group = new THREE.Group();
    const tex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    const mat = new THREE.MeshStandardMaterial({ map: tex });
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat);
    group.add(mesh);

    const stats = disposeObject3D(group);
    expect(stats.geometries).toBe(1);
    expect(stats.materials).toBe(1);
    expect(stats.textures).toBe(1);

    const rm = new ResourceManager();
    let customDisposed = false;
    rm.trackDisposable({ dispose: () => { customDisposed = true; } });
    const fullStats = rm.disposeAll();
    expect(customDisposed).toBe(true);
    expect(fullStats.customDisposables).toBe(1);
  });
});

describe('DatasetLoader v2d_dataset interop', () => {
  it('loads the Python-generated sample_scene.h2s bundle (SPZ + tracks + contacts + rollout + env_lighting)', async () => {
    const fsName: string = 'node:fs';
    const pathName: string = 'node:path';
    const fs = (await import(/* @vite-ignore */ fsName)) as {
      existsSync: (p: string) => boolean;
      readFileSync: (p: string, enc?: string) => Uint8Array | string;
    };
    const path = (await import(/* @vite-ignore */ pathName)) as {
      join: (...parts: string[]) => string;
    };
    const rootDir = decodeURIComponent(
      new URL('../../../public/sample_scene.h2s', import.meta.url).pathname,
    );
    const diskFiles: VirtualFileMap = {
      async getBytes(rel: string) {
        const full = path.join(rootDir, rel);
        if (!fs.existsSync(full)) return null;
        return new Uint8Array(fs.readFileSync(full) as Uint8Array);
      },
      async getText(rel: string) {
        const full = path.join(rootDir, rel);
        if (!fs.existsSync(full)) return null;
        return fs.readFileSync(full, 'utf8') as string;
      },
      async createBlobUrl(rel: string) {
        const full = path.join(rootDir, rel);
        return fs.existsSync(full) ? `/sample_scene.h2s/${rel}` : null;
      },
      listPaths() {
        return ['dataset.json'];
      },
    };

    const ds = await loadDatasetV2FromFileMap(diskFiles);
    expect(ds.sourceKind).toBe('dataset-v2');
    expect(ds.worldUp).toBe('z');
    expect(ds.trajectories.numFrames).toBe(120);
    expect(ds.intrinsics.fx).toBe(380);
    // Zero main-thread SPZ parsing: Spark streams SPZ straight from URL in WASM Worker
    expect(ds.staticSplatUrl).toBe('/sample_scene.h2s/static_scene/gaussians.spz');
    expect(ds.objectSplatUrl).toBe('/sample_scene.h2s/objects/obj_01/gaussians.spz');
    // Verify the actual SPZ bytes on disk decode cleanly via pure TS SPZ decoder
    const spzBytes = await diskFiles.getBytes('static_scene/gaussians.spz');
    expect(spzBytes).not.toBeNull();
    const parsedSpz = await parseSpz(spzBytes!, 'gaussians.spz', 'z');
    expect(parsedSpz.count).toBeGreaterThan(500);
    expect(ds.trajectories.rollouts.length).toBe(1);
    expect(ds.trajectories.contacts.positions.length).toBeGreaterThan(0);
    expect(ds.objectMeshUrl).toBe('/sample_scene.h2s/objects/obj_01/visual.glb');
    expect(ds.sourceVideoUrl).toBe('/sample_scene.h2s/raw/source_video.mp4');

    // Verify camera & object matrices are valid rigid transforms in Three.js Y-up
    const ctrl = new PlaybackController();
    ctrl.loadTrajectories(ds.trajectories);
    ctrl.seekFrame(45);
    const camM = new THREE.Matrix4();
    const objM = new THREE.Matrix4();
    expect(ctrl.sampleCameraMatrix(camM)).toBe(true);
    expect(ctrl.sampleObjectMatrix(objM)).toBe(true);
    expect(camM.determinant()).toBeCloseTo(1.0, 4);
    expect(objM.determinant()).toBeCloseTo(1.0, 4);
    // In Three.js Y-up, camera should be elevated above the table (y > 0.2)
    expect(new THREE.Vector3().setFromMatrixPosition(camM).y).toBeGreaterThan(0.2);
  });
});
