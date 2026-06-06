# Quark Soup — a WebGPU toy field theory

![Quark Soup preview](assets/preview.png)

A 2D, GPU-accelerated particle playground built on **raw WebGPU** (no engine). It
starts from a random "soup" of quarks and electrons and lets composite structure
emerge from physics alone — quarks confine into protons and neutrons, electrons
fall into orbits and form atoms, nuclei clump together, and the soup glows as it
radiates and cools. Particles are pure state vectors; **identity is read out,
never stored**.

Everything — forces, integration, photon transport, density fields, rendering —
runs in WebGPU compute and render shaders. Open the in-app **? Overview** for a
guided, math-aware tour, and hover the **ⓘ** badges on any control for a one-line
explanation.

> Requires a browser with **WebGPU** (recent Chrome / Edge, or Safari) and
> hardware acceleration enabled. There is no WebGL2 fallback by design; an
> unsupported browser shows a capability notice.

## Quick start

```bash
npm install
npm run dev      # http://localhost:5173
```

```bash
npm run build    # typecheck + production bundle into dist/
npm run preview  # serve the production build locally
```

## Deploy as a static GitHub Pages site

The build is a fully static bundle, and `vite.config.ts` uses a relative
`base: "./"` so it works from any path (including a project subpath like
`https://<user>.github.io/<repo>/`) without further configuration.

A ready-made workflow at `.github/workflows/deploy.yml` builds and publishes on
every push to `main`/`master`:

1. Push this repo to GitHub.
2. In the repo, go to **Settings → Pages** and set **Source: GitHub Actions**.
3. Push to the default branch (or run the workflow manually). The action builds
   `dist/` and deploys it; your site appears at the URL shown in the workflow's
   `deploy` step.

To publish by hand instead, run `npm run build` and serve / upload the `dist/`
folder anywhere static (Pages, Netlify, an S3 bucket, …). A `public/.nojekyll`
file is included so Pages serves the asset folders untouched.

## What's in the box

- **Four forces** (compute kernel): softened Coulomb, an SU(3)-style color/strong
  force whose sign rewards colorlessness, an optional residual Yukawa nucleon–nucleon
  attraction, and a spin/charge-gated Pauli repulsion. The key tuning constraint is
  `kColor >> kE` so the strong force wins inside a hadron.
- **Scales to large soups.** The default solver is O(N&nbsp;log&nbsp;N): a uniform
  grid handles the short-range forces (color/Pauli/Yukawa + photon absorption) over a
  local cell neighborhood, and a GPU Barnes-Hut multipole tree (monopole + dipole,
  opening angle θ) handles long-range Coulomb — far clumps approximated, near cells
  summed exactly. Toggle it off (`Performance` panel) for the exact O(N²) reference.
  `world size` grows the box so a bigger `N` (up to 32k) keeps a sensible density.
- **Photons & radiation.** Excitable matter absorbs and emits photons of one
  energy gap; photons stream ballistically and usually escape the walls, making
  radiation the soup's main energy sink. An optional **spin selection rule** gates
  the emit/absorb vertex on angular-momentum consistency.
- **Identity classifier.** A throttled, read-only CPU pass groups quarks
  (grid + union-find), tests colorlessness and charge, attaches electrons, and
  labels what formed: free quark, proton, antiproton, neutron, meson, electron,
  positron, atom, ion, deuteron, alpha (helium nucleus), nucleus, baryon. Floating
  tags glide with their cluster; the legend lists every short notation.
- **Presets & add tool.** Click-drag to spawn single particles or composite
  presets (proton, neutron, meson, hydrogen, deuteron, alpha, helium), with a
  chosen initial excitation level.
- **Overlays.** SDF particles, color/charge fields, velocity/temperature,
  metaball density blobs, and identity labels.
- **Energy ledger & stats.** Kinetic + potential + internal energy plus radiated,
  escaped and leaked buckets, so conservation is checkable in the Stats panel.

## Headless parameter calibration

The simulation's constants are hand-tuned, but a headless optimizer can search
for robust values against a suite of seeded benchmark scenarios (each with a
known expected outcome). It runs on a real GPU via Dawn — no browser:

```bash
npm run optimize -- --budget 20 --seeds 5 --search-seeds 3 --jitter 1
```

This writes `public/tuned-params.json` (physics params + classifier thresholds).
Load it in the UI from the **Scenarios / tuned params** panel ("Load tuned").

## Layout

```
src/
  main.ts                  bootstrap, capability check, frame loop, default scene
  gpu/        device, buffers, pipelines, shared WGSL chunk
  sim/        forces/photons/reduce .wgsl, Simulation.ts, Classifier.ts,
              scenarios.ts, BenchmarkRunner.ts, optimizer.ts, init.ts
  render/     particle.wgsl, ParticleSDF.ts, metaballs, overlays/, Renderer.ts
  ui/         Controls.ts, OverviewDialog.ts, Legend.ts, LabelsOverlay.ts,
              AddParticleTool.ts, Camera.ts, panels, infoTips.ts
  state/      particle.ts (packing), uniforms.ts, constants.ts, presets.ts, labels.ts
scripts/
  optimize.ts              headless calibration entry (Dawn WebGPU)
  build-shaders.mjs        reconstruct full WGSL modules for offline validation
```

### Validating shaders offline

Shader modules are `COMMON_WGSL` (shared structs) + each `.wgsl`. To validate the
exact combined source with [naga](https://github.com/gfx-rs/wgpu):

```bash
node scripts/build-shaders.mjs           # writes .wgsl-check/*.wgsl
for f in .wgsl-check/*.wgsl; do naga "$f"; done
```

## Limitations (what we fake)

This is a deliberate **caricature**, not the Standard Model — see the in-app
Overview for the full discussion. In short: it's 2D and classical (no
wavefunctions); the constants are tuned, not derived; the strong force is a smooth
pairwise pull, so there's no true flux-tube confinement or string-breaking;
excitation is an integer counter rather than a real spectrum (no spectral lines);
and identity is a tunable heuristic that can flicker near phase boundaries.

Implements [particle-sim-spec.md](particle-sim-spec.md).
