# Quark-Soup Particle System — Implementation Spec

A 2D GPU-accelerated particle simulation that starts from a random "soup" of quarks
and electrons and lets composite structure (nucleons → atoms) emerge from physics,
never from hardcoded labels. Rendered with SDFs, simulated on the GPU — built on **raw
WebGPU** (no engine), so compute and render share buffers with zero abstraction in between.

---

## 1. Goals & non-goals

**Goals**
- Initialize a configurable soup of *state-vector* particles (no type labels stored).
- Simulate three binding tiers on the GPU: color (strong/short), residual-color &
  Coulomb (medium), forming nucleons → nuclei → atoms.
- Render every particle as an SDF, color-coded by any chosen state channel.
- Interactive controls: play/pause, sim speed, add custom particles, switch color modes,
  toggle overlay layers.

**Deferred (explicitly out of scope for v1)**
- String breaking / quark–antiquark pair production.
- Stable-state / identity detection (the classifier). Overlays that *would* read it are
  stubbed but disabled.
- 3D. This is strictly 2D.
- Quantized orbital shells / excitation transitions (kept in the state vector, unused in v1).

---

## 2. Tech stack & rendering path

| Concern | Choice | Rationale |
|---|---|---|
| API | **Raw WebGPU** (no engine) | Sim is fundamentally a compute kernel + one instanced draw; an engine's scene graph buys little in 2D and adds abstraction over the buffers we care about. |
| Shader language | WGSL | The only language WebGPU accepts; compute and render kernels both. |
| Compute | WebGPU compute pipeline, `dispatchWorkgroups` | True compute, as requested. |
| Particle render | Instanced quads, SDF in fragment shader | One draw call, sharp at any zoom. |
| Force model | O(N²) all-pairs in compute | Simple, exact, fine to a few thousand particles. |
| Language/build | TypeScript + Vite | Fast HMR; typed struct/packing helpers map cleanly onto the WGSL layout. |
| UI | `lil-gui` + a plain `<canvas>`/DOM overlay | Panels for sliders; overlay for add-particle drag and readouts. |

> **Why O(N²) is acceptable:** at N ≤ ~2048 the all-pairs loop is a few million ops/frame
> on the GPU — trivial. A uniform-grid neighbor search is noted in §8 as the scaling upgrade
> once N matters, but it is not needed for v1.

**No fallback.** WebGPU is the target; on an unsupported browser the app shows a capability
notice rather than carrying a second WebGL2/GPGPU render path. (If portability later
matters, the state layout in §3 is identical to what a `GPUComputationRenderer`-style
fragment-GPGPU port would need — but it's deliberately out of scope.)

### 2.1 The one architectural rule that matters: no GPU→CPU readback

The classic killer for GPU particle systems is mapping the result buffer back to the CPU
each frame to feed the renderer. We never do this. The particle storage buffer the compute
shader **writes** is the same buffer bound as the **instance/vertex source** for the SDF
draw. Data stays GPU-resident end to end; the CPU only touches it for the add-particle tool
and for occasional, throttled readbacks behind the readouts (§7).

### 2.2 WebGPU plumbing (what the engine would otherwise hide)

Going raw means owning this explicitly:

- **Init:** `navigator.gpu.requestAdapter()` → `adapter.requestDevice()` → configure a
  `GPUCanvasContext` with the preferred format. Guard for `navigator.gpu` absence.
- **Buffers:**
  - Two `STORAGE` particle buffers for ping-pong (`usage: STORAGE | VERTEX | COPY_SRC | COPY_DST`).
    `VERTEX` so the same buffer feeds the render pass; `COPY_SRC` for throttled readback.
  - A `UNIFORM` buffer for sim params (force constants, dt, N, mode flags), updated from UI.
  - A small `COPY_DST | MAP_READ` staging buffer for readouts (total KE, momentum).
- **Bind group layouts:** one for compute (binding 0 = particlesIn read, 1 = particlesOut
  read-write, 2 = uniforms); one for render (binding 0 = uniforms; particle buffer enters as
  a vertex buffer, not a bind-group resource). Build **two bind groups** that swap which
  storage buffer is in/out each step.
- **Pipelines:** one `GPUComputePipeline` (the force/integrate kernel), one
  `GPURenderPipeline` (SDF instanced quads). Both compiled from WGSL `shaderModules`.
- **Frame loop:** `requestAnimationFrame` →
  (1) update uniform buffer · (2) `computePass.dispatchWorkgroups(ceil(N/wgSize))` ·
  (3) swap ping-pong bind group · (4) `renderPass` draws the instanced SDF quads reading the
  freshly written buffer · (5) submit. Pausing skips (2)–(3) only; render still runs.
- **Workgroup size:** start at 64; one invocation per particle, `@workgroup_size(64)`.

---

## 3. The state vector (GPU layout)

Each particle is a pure state vector. **No `type`, no `bound_to`.** Identity and binding
are read out later, never stored.

Stored in a WebGPU storage buffer. Recommended packing (WGSL `struct`, see alignment note):

```
struct Particle {
  pos      : vec2<f32>,   // position
  vel      : vec2<f32>,   // velocity  (KE = ½ m v²)
  color    : vec2<f32>,   // color-charge vector in SU(3) root plane; (0,0)=colorless
  charge   : f32,         // +2/3, -1/3, -1, 0, ...
  mass     : f32,         // 0 = massless carrier
  spin     : f32,         // ±0.5 fermion, ±1 boson
  excite   : f32,         // quantized internal level (unused in v1, reserved)
  energy   : f32,         // explicit scalar for massless carriers only
  _pad     : f32,         // pad to 48 bytes (12 f32) for clean alignment
}
```

> **WGSL alignment gotcha:** `vec2<f32>` has 8-byte alignment in storage buffers, scalars
> 4-byte. Laid out as three `vec2`s (24 B) then five `f32`s + pad (24 B) the struct is 48 B
> with no internal padding surprises — but verify with the layout your JS packing helper
> produces (`state/particle.ts`) against what WGSL expects, since silent misalignment is the
> most common raw-WebGPU bug. Keeping the three `vec2`s first makes this robust.

Two such buffers (ping-pong): `particlesA`, `particlesB`. Each step reads one, writes the
other; the render pass draws from whichever was just written.

### Color-charge encoding (the important bit)

Color is **not** a label — it is a 2D vector in the SU(3) root plane. Three colors are
unit vectors 120° apart; anticolors are their negatives.

```
R  = ( cos 90°,  sin 90°)  = (0, 1)
G  = ( cos210°,  sin210°)  = (-0.866, -0.5)
B  = ( cos330°,  sin330°)  = ( 0.866, -0.5)
R̄ = -R,  Ḡ = -G,  B̄ = -B
leptons/photons: (0, 0)
```

**Colorless ⇔ vector sum ≈ (0,0).** R+G+B = 0 (baryon); R+R̄ = 0 (meson). One vector,
one "near origin?" test — replaces the old three-boolean ΔR=ΔG=ΔB check.

---

## 4. Physics — the compute step

One compute dispatch per particle per substep. For particle `i`, accumulate force over
all `j ≠ i`, integrate, write to `particlesOut`.

### 4.1 Forces (summed)

Let `d = pos_j - pos_i`, `r = length(d)`, `r̂ = d / r`, with softening `ε`.

**(a) Coulomb (electric)** — long range, weakest.
```
F_coul = k_e * (q_i * q_j) / (r² + ε²) * (-r̂)   // repel like, attract unlike
```
Softening `ε ≈ a₀` (sim Bohr radius) prevents the r→0 singularity.

**(b) Color attraction toward local cancellation** — short range, strongest.
Rather than explicit flux tubes, each particle is pulled so its *neighborhood color sum*
relaxes to zero. Compute the local residual then push along it:
```
C_local_i = Σ_j ( color_j * w(r) ),   w(r) = exp(-r / r_color)   // weight near neighbors
F_color   = -κ_color * dot(color_i, C_local_i) * <gradient of C_local wrt pos_i>
```
Practical simplification that integrates stably and confines:
```
// pairwise form: a colored pair is pulled together in proportion to how much
// bringing them closer cancels color.
align      = dot(color_i, color_j)          // <0 means colors partially cancel
F_color   = κ_color * (-align) * w(r) * r̂    // cancelling colors attract; like colors repel
```
Because uncancelled color does not weaken with distance the way Coulomb does, dragging a
quark out leaves a growing residual that pulls it back — **confinement-like behavior with
no explicit string.**

**(c) Residual nuclear (Yukawa)** — short range, between (near-)colorless masses.
```
F_yuk = -k_yuk * exp(-r / r0) / r * r̂        // attractive, only m>0 & |color|≈0
```
Try first *without* this (residual color may already bind nucleons); enable as fallback.

**(d) Pauli exclusion** — same-spin same-charge fermions repel hard at short range.
```
if (spin_i==spin_j && charge_i==charge_j && r < r_pauli)
   F_pauli = k_pauli / (r² + ε²) * r̂          // strong short-range repulsion
```

### 4.2 Critical tuning constraint

Inside a proton, two up quarks (both +2/3) must sit together despite Coulomb repulsion.
The strong force must dominate:
```
κ_color  >>  k_e        // e.g. start κ_color ≈ 100 * k_e
```
This *will* be the first thing you hit on run 1. It's physically correct (strong ≫ EM at
nucleon scale) and is exposed as a live slider.

### 4.3 Integration

Velocity-Verlet or semi-implicit Euler with a global `dt` scaled by the **sim-speed**
control. Clamp max speed (a crude `c_sim`) to keep massless carriers and hot particles
from tunneling through everything in one step. Optional velocity damping slider acts as a
"cooling" knob so the soup can condense.

### 4.4 Massless carriers (photons), v1 stance

Per the prior design: virtual photons are *implicit* in the Coulomb term (no particle
spawned). Real photons (emission/absorption from transitions) are **deferred with the
classifier**, since they're driven by excitation transitions we're not running in v1.
The `energy` scalar and spin=±1, mass=0 slots exist so they can be added without schema
changes.

---

## 5. Rendering — SDFs

### 5.1 Approach
A single instanced draw: one unit quad (4 verts / triangle-strip, or 6 indexed), instanced
N times. The vertex shader reads the particle's `pos`/`mass` from the particle buffer (bound
as an instance-step vertex buffer, or indexed via `@builtin(instance_index)` into the
storage buffer) and places/scales the quad. The fragment shader evaluates a circle SDF and
antialiases the edge in screen space; radius derived from `mass` (or constant per channel).
Crisp at any zoom, one draw call.

```wgsl
// fragment, per particle (WGSL)
let d = length(localUV) - r;
let aa = fwidth(d);                       // screen-space antialias width
let a  = 1.0 - smoothstep(-aa, aa, d);
if (a < 0.01) { discard; }
return vec4(rgb, a);
```

Blend state: standard alpha blending so soft edges composite. Particles need no depth test
in 2D (draw order is fine), so the pipeline can disable depth.

### 5.2 Optional metaball mode
For visualizing *clusters* (a nucleon as one blob), render particle SDF fields additively
into an offscreen `rgba16float` texture, then a fullscreen pass thresholds the summed field —
classic metaballs. Toggleable; off by default for clarity. This is the SDF feature that
makes emergent clusters read as single objects.

### 5.3 Color modes (the channel selector)
A uniform `colorMode` selects what maps to hue. All are post-render reads of state — no
sim change:

| Mode | Maps |
|---|---|
| `colorCharge` | hue = atan2(color.y, color.x); grey if colorless. Shows R/G/B directly. |
| `electricCharge` | red = +, blue = −, grey = 0. |
| `spin` | up vs down two-tone. |
| `speed/KE` | heatmap of ½mv² — the "temperature" view. |
| `mass` | size + shade. |
| `label` (stubbed) | classifier output; disabled until detection ships. |

---

## 6. Overlay layers (toggleable)

Each is an independent pass reading the same particle buffer; all default-off except
"particles".

1. **Particles** (base SDF render). *On.*
2. **Color field** — low-res texture of summed color vector, visualized as flow/hue.
3. **Charge field** — summed Coulomb potential as a heatmap.
4. **Velocity / temperature** — per-particle KE heat or velocity arrows.
5. **Binding overlay** (stub) — would shade particles where `KE + V < 0`. *Disabled (needs
   per-particle potential accumulation; wire the buffer, gate the UI).*
6. **Identity labels** (stub) — classifier output. *Disabled (deferred).*

> Stubs are wired into the UI as disabled toggles so the architecture is visibly there and
> turning them on later is a localized change.

---

## 7. UI / controls

- **Play / Pause** — halts the compute dispatch (render continues).
- **Sim speed** — scales `dt` (e.g. 0.1×–8×). Independent of render FPS.
- **Step** — single substep while paused.
- **Reset / Reseed** — regenerate soup from current init params.
- **Init params panel** — N particles, u/d/electron ratios, temperature (init velocity
  spread), box size, random seed.
- **Force sliders (live)** — `k_e`, `κ_color`, `k_yuk` (+ Yukawa on/off), `k_pauli`,
  `r_color`, `r0`, `r_pauli`, softening `ε`, damping/cooling, max speed.
- **Color mode** dropdown (§5.3).
- **Overlay toggles** (§6).
- **Add-particle tool** — click to place; panel sets charge, color (R/G/B/R̄/Ḡ/B̄/none),
  spin, mass, initial velocity (drag to set). Writes one packed `Particle` into the storage
  buffer at index `N` via `queue.writeBuffer(buf, N*STRIDE, data)` and increments `N` in the
  uniform buffer (allocate buffers at a `maxParticles` capacity up front so there's room).
- **Camera** — pan/zoom; an orthographic view-projection in the uniform buffer (no engine
  camera). Mouse wheel = zoom, drag = pan, updates the matrix uniform.
- **Readouts** — N, FPS, total KE ("temperature"), total momentum (conservation sanity
  check). KE/momentum come from a throttled (~4 Hz, not per-frame) reduction: either a small
  reduction compute pass into the staging buffer, or a downsampled CPU readback. Never read
  back the full buffer every frame.

UI: `lil-gui` for the slider/dropdown/toggle panels; a plain DOM/`<canvas>` overlay for the
add-particle drag, camera input, and readouts.

---

## 8. Architecture & file layout

```
/src
  main.ts                  // bootstrap, capability check, frame loop, ping-pong swap
  gpu/
    device.ts              // adapter/device/context init, canvas configure, resize
    buffers.ts             // particle ping-pong buffers, uniform buffer, staging buffer
    pipelines.ts           // compute + render pipeline & bind group layout creation
  sim/
    forces.wgsl            // the compute kernel (§4): forces + integrate
    Simulation.ts          // owns buffers/bind groups, dispatch, uniform updates
    init.ts                // soup seeding (seeded RNG, u/d/electron ratios)
  render/
    particle.wgsl          // instanced SDF vertex+fragment (§5.1), color-mode branch
    ParticleSDF.ts         // render pipeline wiring, draw call
    metaballs.wgsl         // optional cluster field (§5.2)
    overlays/              // color-field / charge-field / velocity passes (§6)
  ui/
    Controls.ts            // lil-gui panels bound to the uniform buffer
    AddParticleTool.ts     // click-drag placement → queue.writeBuffer
    Camera.ts              // ortho view-projection uniform, pan/zoom input
  state/
    particle.ts            // Particle struct constants, JS↔WGSL packing/stride helpers
    constants.ts           // color basis vectors, default force params
```

**Hard boundary:** the sim writes the particle buffer; everything in `/render` and the
classifier (future) only *reads* it. No render code mutates state; no sim code knows about
"protons." This is what keeps detection a pure post-processing add-on.

**Scaling (shipped):** the O(N²) loop is now the fallback (`accel` off). The default
path bins particles into a uniform grid each step (counting sort: count → prefix scan
→ scatter) and sums the short-range forces over the local cell neighborhood, while
long-range Coulomb is evaluated with a GPU Barnes-Hut multipole pyramid built over the
same grid (per-node monopole + dipole; opening-angle θ acceptance; near leaves
direct-summed with the exact softened kernel). Overall ~O(N log N). The state layout is
unchanged; the grid/tree live in side buffers (`cellCount/cellStart/cellCursor`,
`sortedIdx`, `treeNodes`) and the kernels just switch how they gather neighbors.

---

## 9. Build phases

1. **Device bring-up** — adapter/device/context init, capability notice on absence, clear
   color each frame, resize handling. Confirm WebGPU is live before anything else.
2. **Static SDF render** — allocate the particle buffer, seed a handful of fixed particles
   on the CPU, draw them as instanced SDF quads with an ortho camera + pan/zoom. Verify SDF
   crispness and that the buffer feeds the vertex stage directly (no readback).
3. **Compute integration** — ping-pong buffers + bind-group swap, a trivial kernel
   (free drift), uniform buffer wired to a dt/sim-speed slider, play/pause/step. Add the
   throttled momentum readout as a conservation check on the integrator.
4. **Forces** — add Coulomb, then color attraction, then Pauli to `forces.wgsl`. Tune
   `κ_color ≫ k_e`. Goal: a random u/d soup clusters into colorless triplets.
5. **Electrons + atoms** — seed electrons (color = 0,0), let Coulomb bind them to nucleons;
   watch atoms loosely form under cooling (damping).
6. **UI pass** — all force sliders live, color-mode dropdown, add-particle tool
   (`writeBuffer` + N increment), reseed/seed control.
7. **Overlays** — color field, charge field, velocity passes; wire (disabled)
   binding/label stubs.
8. **Polish** — metaball cluster mode, full readouts, performance check toward the N ceiling.

---

## 10. Open tuning questions (expect to iterate)

- Absolute scale of `κ_color` vs `k_e` for reliable nucleon formation without collapse.
- Whether residual *color* alone binds nucleons into nuclei or Yukawa must be enabled.
- Softening `ε` and `max speed` to keep integration stable while still allowing tight
  binding.
- Cooling schedule (damping) that lets atoms condense without freezing the whole soup.
