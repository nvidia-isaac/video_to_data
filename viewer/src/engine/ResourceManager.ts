import * as THREE from 'three';

export interface DisposableLike {
  dispose: () => void;
}

export interface DisposalStats {
  geometries: number;
  materials: number;
  textures: number;
  customDisposables: number;
  blobUrls: number;
}

const MATERIAL_TEXTURE_KEYS = [
  'map',
  'alphaMap',
  'aoMap',
  'bumpMap',
  'clearcoatMap',
  'clearcoatNormalMap',
  'clearcoatRoughnessMap',
  'displacementMap',
  'emissiveMap',
  'envMap',
  'iridescenceMap',
  'iridescenceThicknessMap',
  'lightMap',
  'metalnessMap',
  'normalMap',
  'roughnessMap',
  'sheenColorMap',
  'sheenRoughnessMap',
  'specularColorMap',
  'specularIntensityMap',
  'thicknessMap',
  'transmissionMap',
] as const;

/**
 * Recursively disposes a Three.js Object3D subtree (geometries, materials, and attached textures).
 * Returns exact counts of disposed GPU objects for diagnostics & leak verification.
 */
export function disposeObject3D(root: THREE.Object3D): Omit<DisposalStats, 'customDisposables' | 'blobUrls'> {
  const seenGeo = new Set<THREE.BufferGeometry>();
  const seenMat = new Set<THREE.Material>();
  const seenTex = new Set<THREE.Texture>();

  root.traverse((obj) => {
    const meshLike = obj as THREE.Object3D & {
      geometry?: THREE.BufferGeometry;
      material?: THREE.Material | THREE.Material[];
    };
    if (meshLike.geometry && !seenGeo.has(meshLike.geometry)) {
      seenGeo.add(meshLike.geometry);
      meshLike.geometry.dispose();
    }
    if (meshLike.material) {
      const mats = Array.isArray(meshLike.material) ? meshLike.material : [meshLike.material];
      for (const mat of mats) {
        if (!mat || seenMat.has(mat)) continue;
        seenMat.add(mat);
        const rec = mat as unknown as Record<string, unknown>;
        for (const key of MATERIAL_TEXTURE_KEYS) {
          const tex = rec[key];
          if (tex && typeof (tex as THREE.Texture).dispose === 'function' && !seenTex.has(tex as THREE.Texture)) {
            seenTex.add(tex as THREE.Texture);
            (tex as THREE.Texture).dispose();
          }
        }
        mat.dispose();
      }
    }
  });

  return {
    geometries: seenGeo.size,
    materials: seenMat.size,
    textures: seenTex.size,
  };
}

/**
 * Centralized GPU & Blob URL resource lifecycle manager.
 * Guarantees deterministic cleanup on dataset switch, renderer switch, or unmount.
 */
export class ResourceManager {
  private objects = new Set<THREE.Object3D>();
  private disposables = new Set<DisposableLike>();
  private blobUrls = new Set<string>();
  private totalDisposed: DisposalStats = {
    geometries: 0,
    materials: 0,
    textures: 0,
    customDisposables: 0,
    blobUrls: 0,
  };

  trackObject<T extends THREE.Object3D>(obj: T): T {
    this.objects.add(obj);
    return obj;
  }

  trackDisposable<T extends DisposableLike>(res: T): T {
    this.disposables.add(res);
    return res;
  }

  trackBlobUrl(url: string): string {
    if (url.startsWith('blob:')) {
      this.blobUrls.add(url);
    }
    return url;
  }

  trackBlobUrls(urls: readonly string[]): void {
    for (const url of urls) this.trackBlobUrl(url);
  }

  getActiveCounts(): { objects: number; disposables: number; blobUrls: number } {
    return {
      objects: this.objects.size,
      disposables: this.disposables.size,
      blobUrls: this.blobUrls.size,
    };
  }

  getTotalDisposed(): DisposalStats {
    return { ...this.totalDisposed };
  }

  disposeAll(): DisposalStats {
    const stats: DisposalStats = {
      geometries: 0,
      materials: 0,
      textures: 0,
      customDisposables: 0,
      blobUrls: 0,
    };

    for (const obj of this.objects) {
      const sub = disposeObject3D(obj);
      stats.geometries += sub.geometries;
      stats.materials += sub.materials;
      stats.textures += sub.textures;
    }
    this.objects.clear();

    for (const item of this.disposables) {
      try {
        item.dispose();
        stats.customDisposables++;
      } catch {
        // Ignore already-disposed GPU handles
      }
    }
    this.disposables.clear();

    for (const url of this.blobUrls) {
      try {
        if (typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
          URL.revokeObjectURL(url);
        }
        stats.blobUrls++;
      } catch {
        // Ignore invalid URL
      }
    }
    this.blobUrls.clear();

    this.totalDisposed.geometries += stats.geometries;
    this.totalDisposed.materials += stats.materials;
    this.totalDisposed.textures += stats.textures;
    this.totalDisposed.customDisposables += stats.customDisposables;
    this.totalDisposed.blobUrls += stats.blobUrls;

    return stats;
  }
}

export const studioResources = new ResourceManager();
