# Addendum B — Statistics Page, Boundary Conditions & Edge Dissipation

**Extends:** `particle-sim-spec.md` (base) and `particle-sim-spec-addendum-photon-sources.md`
(Addendum A). Additive — only deltas. References §N point to the base spec; §AN to Addendum
A; §BN to this document.

**What it adds / changes**
1. A **statistics page** — time-series of forces, energy, heat, entropy proxies, populations
   (§B1).
2. **Boundary conditions** — a per-class reflect / escape / periodic rule (§B2). This is
   where "can photons escape or are they reflected?" is answered.
3. **Removes global velocity damping** (base §4.3) in favor of **edge dissipation** — a
   thermal-wall coefficient applied only at boundaries (§B3). This is the user's proposal and
   is the more physically faithful model.

---

## B1. Statistics page

### B1.1 Purpose
Watch the system *evolve*: how energy moves between kinetic / potential / radiated, how the
populations (free quarks → nucleons → atoms, photon count) shift, and how "ordered" the soup
becomes over time. Time-series plots, not just instantaneous readouts.

### B1.2 Metrics

**Energy & heat**
- **Total kinetic energy** `Σ ½ m v²` — the "heat" / temperature proxy (base §7 already
  surfaces this instantaneously; here it's plotted over time).
- **Total potential energy** `Σ V(r)` over pairs — Coulomb + color + (Yukawa). This is the
  expensive one; see B1.4.
- **Radiated energy** — cumulative `energy` of photons that have **escaped** the boundary
  (only meaningful once escape is enabled, §B2). This is the energy leaving the system.
- **Total energy** `KE + PE + radiated` — should be ~flat under reflecting/periodic walls
  (conservation check); should *decline* (into radiated) when photons escape.

**Momentum**
- **Total momentum vector** `Σ m v` — conservation sanity check. Drifts only if a boundary or
  injector breaks symmetry (e.g. directional rain, §A2).

**Per-force contribution**
- Mean / total **force magnitude per channel** (Coulomb, color, Pauli, Yukawa) — shows which
  force dominates as structure forms. Accumulate per-channel during the force loop (§B1.4).

**Populations** (read off without the full classifier — cheap proxies)
- **Photon count** (active pool slots), split host-rain vs kernel-emitted if useful.
- **Colorless-cluster count** — count local color sums near zero (a cheap precursor to real
  nucleon detection, still short of the deferred classifier).
- **Mean cluster size** / fraction of particles in a bound neighborhood (`KE + V_local < 0`).

**Entropy proxies — labeled as proxies, not thermodynamic S**
> True thermodynamic entropy is not directly computable from instantaneous positions and
> velocities. These are *proxies*, and the UI labels them as such.
- **Velocity (Boltzmann) entropy** — bin particle speeds into a histogram, normalize to a
  distribution `p_i`, compute `S_v = −Σ p_i ln p_i`. Rises as the speed distribution spreads
  toward Maxwell-Boltzmann; a useful "thermalization" indicator.
- **Spatial (Shannon) entropy** — overlay a coarse grid, count occupancy per cell → `p_i`,
  `S_x = −Σ p_i ln p_i`. *Falls* as particles clump into structure (soup → atoms), so it
  reads as an "order forming" signal. Plotting both is informative: thermalizing while
  condensing shows `S_v` up, `S_x` down.

### B1.3 Display
- A toggleable **Stats page / panel** (overlay or side panel). Multiple small line charts
  (sparkline-style), each metric vs time, with a shared scrolling time axis.
- Ring-buffer history per metric (fixed length, e.g. last N samples); oldest scrolls off.
- Pause freezes the plots; Reseed clears history.
- Optional CSV export of the history buffers (one throttled `MAP_READ` copy, not a hot path).

### B1.4 Computing the metrics without breaking the no-readback rule
Base §2.1 forbids per-frame full-buffer GPU→CPU readback. Stats respect this:

- **Reductions run on the GPU.** Sums (KE, momentum, per-force totals) are computed by a
  reduction compute pass into the small staging buffer (base §7 already uses this for KE /
  momentum). Histograms (entropy) use `atomicAdd` into a small bin buffer in a dedicated
  pass.
- **Per-force totals** are accumulated *inside the existing force kernel* (§4.1): each
  particle adds its per-channel force magnitude into a workgroup-reduced accumulator, written
  to the stats buffer. Near-free — the forces are already being computed.
- **Sampling rate ≠ frame rate.** Stats are sampled at a low fixed rate (~4–10 Hz, base §7's
  throttle), pushed into the host ring buffers for plotting. Time-series needs history, not
  per-frame resolution.
- **PE cost note.** Total potential energy is O(N²) like the forces. Fold it into the force
  kernel's pair loop (accumulate `V(r)` alongside `F(r)` — same pairs, marginal extra cost)
  rather than a separate pass.

### B1.5 New state
```
StatsSample {            // one time-step sample, host-side ring buffer
  t            : f32
  ke, pe, radiated : f32
  momentum     : vec2<f32>
  forceTotals  : { coulomb, color, pauli, yukawa : f32 }
  photonCount  : u32
  clusterCount, meanClusterSize : f32
  sEntropyVel, sEntropySpatial  : f32
}
// GPU-side: a stats reduction buffer (sums + histogram bins), copied to staging at sample rate.
```

---

## B2. Boundary conditions

### B2.1 Per-class rule
Each particle class — **{massive particles, photons}** — gets its own boundary rule,
independently selectable. This is where the photon escape/reflect question lives: it's just
the photon row.

| Rule | Behavior | Energy effect |
|---|---|---|
| **Reflect (elastic)** | flip normal velocity component at the wall | conserving — adiabatic wall |
| **Reflect (inelastic)** | flip normal component, scale velocity by `restitution < 1` | removes energy at edge — *thermal wall* (§B3) |
| **Escape (absorb)** | particle crosses the wall and is removed (slot freed) | energy leaves system → counts toward **radiated** (photons) or evaporation (matter) |
| **Periodic (wrap)** | exits one edge, re-enters opposite | conserving, no wall |

### B2.2 Defaults & the coupling to cooling
- **Photons:** default **Escape**. Photons leaving the box is *radiative cooling* — the
  physically correct way a hot gas sheds energy. Toggle to **Reflect** to build a perfect
  optical cavity (mirror box): energy can't radiate away, soup stays hot.
- **Massive particles:** default **Reflect (elastic or mildly inelastic)** — you don't want
  matter evaporating out of the box by default, or you lose your soup.

> **Coupling to flag:** with global damping removed (§B3), *the soup only cools if energy has
> a way out*. The two outs are (a) inelastic matter walls and (b) photons escaping. If you set
> matter = elastic reflect **and** photons = reflect, you've built a perfect insulator —
> total energy is conserved and the soup never condenses. That's a valid experiment (micro-
> canonical, fixed energy), but if you *want* condensation you need at least one dissipative
> boundary. The Stats page (total-energy plot, §B1.2) makes this visible: flat line = closed
> system, declining = cooling.

### B2.3 Periodic caveat
Periodic walls are energy-conserving and clean for short-range forces, but the long-range
**Coulomb** term (§4.1a) is technically inconsistent under naive wrapping (a charge interacts
with both an image and the original). Faithful periodic Coulomb needs a minimum-image
convention (interact with the nearest image only) and is still approximate. Offer periodic,
but note it's approximate for the electric force; it's exact for the short-range color/Pauli/
Yukawa terms.

### B2.4 Implementation
Boundary handling is a short tail block in the **integrate** step of the force kernel
(§4.3), after position update, per class:

```wgsl
// after pos += vel*dt, per particle, branch on class + boundary rule uniform
if (out_of_bounds(pos)) {
  switch (rule_for_class) {
    case REFLECT:  { reflect_normal(&pos, &vel); vel *= restitution; }  // restitution=1 → elastic
    case ESCAPE:   { deactivate(particle); atomicAdd(&stats.radiated, energy_or_ke); }
    case PERIODIC: { wrap(&pos); }
  }
}
```

Escape for photons frees the pool slot (base §4.6 flag-flip) and adds the photon's `energy`
to the radiated accumulator. Escape for matter adds its KE and removes it.

---

## B3. Removing global damping → edge dissipation

### B3.1 The change
**Base §4.3's global velocity damping slider is removed.** It applied friction to every
particle every frame, which (a) is physically a uniform-drag cheat and (b) silently violates
momentum conservation everywhere. Dissipation instead lives **only at the boundary**, as the
`restitution` coefficient on inelastic reflection (§B2.1).

### B3.2 Why this is more faithful
Real systems lose energy at their *interfaces* (a hot gas cools by touching cold walls or by
radiating), not via uniform internal friction. Edge dissipation models exactly that:
- A **thermal wall** (`restitution < 1`) cools particles only when they hit it — energy
  removal localized to the boundary, the bulk dynamics stay Hamiltonian (no spurious
  internal drag).
- Combined with **photon escape** (§B2.2), you get two physical cooling channels:
  conductive/contact cooling (inelastic walls) and **radiative** cooling (photons carrying
  energy out). Both are real; neither is global friction.

### B3.3 Consequences to expect
- Bulk motion is now energy-conserving between wall hits — orbits and clusters won't slowly
  spiral in from artificial drag; they persist until a real interaction changes them. This is
  *better* for seeing stable structure, but means tuning shifts.
- Cooling rate is now set by **how often particles hit the walls** (box size, density, speed)
  and **how leaky the photon boundary is**, not a single damping number. Smaller box / leakier
  photon wall = faster cooling.
- If nothing condenses, the fix is no longer "raise damping" — it's "make a boundary
  dissipative" (lower matter `restitution`, or set photons to escape so radiative cooling
  runs). The Stats total-energy plot tells you which.

### B3.4 Optional: keep a global-damping escape hatch (off by default)
A `globalDamping` slider may remain in the UI **defaulting to 0 (off)**, purely as a debugging
/ force-quench tool (e.g. to freeze the sim for inspection). It is not the intended cooling
mechanism and is documented as such. If you want a clean break, omit it entirely.

---

## B4. UI additions (extends base §7, §A4)

**Boundary panel (new)**
- Per-class dropdowns: **Massive particles** {Reflect-elastic, Reflect-thermal, Escape,
  Periodic}, **Photons** {Reflect, Escape, Periodic}.
- `restitution` slider (shown when a Reflect-thermal rule is selected) — the edge-dissipation
  strength replacing global damping.
- Box size control (couples to cooling rate, §B3.3).
- `globalDamping` slider (default 0, labeled "debug / quench only", §B3.4) — or omit.

**Stats page (new, §B1.3)**
- Toggle to show/hide the stats panel.
- Small multiples: KE, total energy, radiated, momentum, per-force totals, photon count,
  cluster count, `S_v` and `S_x` entropy proxies — each vs time.
- Sample-rate control (4–10 Hz), history length, clear-on-reseed, optional CSV export.

---

## B5. Build phases (extends base §9, §A5)

- **8a. GPU reductions for stats** — extend the existing KE/momentum reduction (base §7) to
  also produce per-force totals (accumulated in the force kernel, §B1.4) and PE (folded into
  the pair loop). Sample into host ring buffers.
- **8b. Entropy histograms** — speed-bin and occupancy-grid atomic histogram passes →
  `S_v`, `S_x`.
- **8c. Stats page UI** — small-multiple time-series charts, sample-rate/history controls,
  CSV export.
- **8d. Boundary conditions** — per-class rule uniforms + the integrate-tail handling
  (§B2.4). Wire radiated-energy accumulation on photon escape.
- **8e. Remove global damping** — delete the global-damping term from integrate (or default
  it to 0), retune cooling via boundaries. Verify on the Stats total-energy plot:
  closed-box = flat, leaky/thermal = declining.

> Order matters: do stats (8a–8c) **before** the boundary/damping change (8d–8e) so the
> energy plots exist to verify that edge dissipation behaves (conservation when closed,
> controlled decline when leaky).

---

## B6. Open tuning questions (extends base §10, §A6)

- `restitution` and box size for a cooling rate that condenses the soup in a watchable time
  without freezing it.
- Photon-escape vs reflect: how leaky to make the optical boundary for visible radiative
  cooling without the soup going cold instantly.
- Entropy bin counts (speed histogram, spatial grid resolution) — too few bins washes out the
  signal, too many makes it noisy.
- Stats sample rate vs plot readability and readback cost.
- Whether to surface "total energy should be flat" as an automated conservation check/alarm
  (drift indicates an integrator or boundary bug).
