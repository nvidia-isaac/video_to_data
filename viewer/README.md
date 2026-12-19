# Human2Sim Studio Viewer

Modern declarative 3D Scene Dataset v2 & 3D Gaussian Splatting viewer built with:
- **React 19** + **TypeScript 5.8** + **Vite 6** + **Tailwind CSS 4**
- **React Three Fiber v10 (`10.0.0-beta.1`) WebGPU** + **Three.js r187 (`WebGPURenderer` + TSL)** + **Drei 11**
- **Spark.js (`@sparkjsdev/spark@2.4.0`)** dual-backend 3DGS engine (native SPZ / PLY / RAD)
- **Vercel UI SDK (`@ui-sdk/core` + `@ui-sdk/react`)** wrapped behind `src/ui/primitives/` (including `AgentBridge`)
- **Zustand** (low-frequency UI state) + imperative `PlaybackController` (zero React re-renders at 60fps)
- **hyparquet** (native browser Parquet decoding for trajectories, contacts, and rollouts)

## R3F v10 WebGPU + Spark 2.4.0 Architecture Note

- **Default Backend (`R3F v10 WebGPU`)**: Initializes `THREE.WebGPURenderer` via R3F v10's async `renderer` factory (with automatic Three.js WebGL2 fallback if the browser lacks `navigator.gpu`) and renders static/object 3DGS natively using our TSL `WebGPUSplatMesh` (`MeshBasicNodeMaterial` + view-space Gaussian billboard falloff) alongside physical PBR GLB meshes, `ShadowCatcherProxy`, and procedural PMREM IBL.
- **Spark Backend (`Spark 2.4 WebGL2`)**: Because `@sparkjsdev/spark@2.4.0`'s `SparkRenderer` currently binds directly to a `THREE.WebGLRenderer` (WebGL2 context), switching to `Spark 2.4 WebGL2` in the top toolbar (or Command Palette `Cmd/Ctrl+K`) cleanly re-initializes the canvas with `WebGLRenderer` + `SparkRenderer` + `SplatMesh`, supporting Spark's native WASM SPZ/RAD/PLY streaming and depth-tested mesh compositing without crashing.

## Modes
- **Replay (`1`)**: Immersive photoreal viewport (>92% area), 3DGS + contact shadow catcher + PBR dynamic object + physical skin MANO hands + Orbit / Exact EgoCam / Follow presets.
- **Inspect (`2`)**: Collapsible diagnostics drawer, multi-track Canvas timeline (tracking status bands, grasp intervals, penetration spikes, reprojection sparkline), instanced contact points/normals, status-colored trajectory ribbons, collision wireframe, camera frustum rig, and zero-allocation depth point cloud.
- **Compare (`3`)**: Camera-locked comparison across Split Wipe Slider, Side-by-Side (2x1), and Onion Skin modes comparing Source Video (+ 2D pinhole reprojection overlay), 3DGS+PBR, Static Visual Mesh, Collision Wireframe, Object 3DGS, and Simulation Rollouts.

## Quickstart

```bash
cd viewer
npm install
npm run dev      # http://127.0.0.1:5173
npm run typecheck
npm test
npm run build
```

Drop any `.h2s` Scene Dataset v2 folder, legacy `result_slam_gravity_aligned/` bundle, or individual `.spz` / `.ply` / `.glb` file onto the window (or click **Open Folder**).
