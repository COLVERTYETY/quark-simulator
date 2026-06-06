# Addendum A — Photon Sources: Pre-Excited Soup & Photon Rain

**Extends:** `particle-sim-spec.md` (the base spec). This document is additive — it does not
restate the base spec, only the deltas. Section references (§4.5, §4.6, §7, etc.) point into
the base spec unless prefixed with **A** (this document).

**What it adds**
1. Pre-excited particles in the initial soup, so emitters exist from frame zero (§A1).
2. A configurable **photon rain** injector — top / all-sides / radial-inward / etc. — as a
   single parameterized source rather than discrete modes (§A2).

Both feed the **same fixed photon pool** defined in base §4.6. Nothing here changes the
force model, the glyph render (§5.4), or the virtual/real split (§4.4).

---

## A1. Pre-excited particles in the initial soup

### A1.1 Why
Base §4.5 emits a photon when a particle drops an `excite` level — but a fresh soup has every
particle at `excite = 0`, so nothing can emit until something first *raises* excite (collision
or absorption). To see emission immediately, seed a fraction of particles already excited.

### A1.2 Seeding rule (extends base `init.ts`)
During soup generation, after assigning each particle's intrinsic state, raise some to a
nonzero `excite`:

```
for each massive particle p:
    if rand() < preExcitedFraction:
        p.excite = randInt(1, maxExciteSeed)      // integer level ≥ 1
```

- Only massive particles (`mass > 0`) — photons/leptons-as-carriers are not "excited."
- `excite` stays an integer level; the energy gap to the next-lower level is what gets
  emitted (base §4.5).
- These particles then relax over the first frames, raining photons until the soup reaches a
  lower-excite equilibrium — a visible "the soup is hot and cooling" opening.

### A1.3 New init params (UI, extends base §7 Init panel)
- `preExcitedFraction` ∈ [0, 1] — share of massive particles seeded excited (default ~0.2).
- `maxExciteSeed` — highest level a seeded particle can start at (default 2–3).
- Optional `exciteSeedBias` — uniform vs weighted toward level 1 (mild) or top (dramatic).

> Reseeding (base §7 Reset/Reseed) re-rolls these, so you can dial "how hot does the soup
> start" and watch the emission burst change.

---

## A2. Photon rain — a single parameterized source

### A2.1 Concept
"Rain from the top," "from all sides toward the center," "radial outward," etc. are all the
same object with different parameters. A **PhotonSource** is four independent choices:

| Param | What it sets | Examples |
|---|---|---|
| **emitter geometry** | *where* photons appear | top edge, all four edges, bounding circle, a point, a swept line |
| **direction rule** | *which way* they travel | fixed vector (downward), inward-to-center, outward-from-center, normal-to-edge, random cone |
| **rate** | photons spawned per second | steady, or burst |
| **energy spectrum** | each photon's `energy` (→ hue, wavelength) | fixed, uniform range, or sampled distribution |

The named patterns you wanted are just presets over these:

- **Rain from top** — geometry = top edge (random x along it); direction = fixed downward
  (0, −1); steady rate.
- **All sides inward** — geometry = all four edges (or bounding circle); direction =
  toward center (`normalize(center − pos)`); steady rate.
- **Radial outward (burst)** — geometry = center point; direction = outward
  (`normalize(pos − center)`, or random angle); burst rate.
- **Sheet / curtain** — geometry = swept line; direction = normal to it.

### A2.2 Where it runs: host-side injector (not the kernel)
The rain is a **CPU-side spawner**, distinct from the in-kernel emission of base §4.5. Each
frame (or on a fixed tick), the host:

1. Computes how many photons to spawn this tick: `count = floor(rate · dt_real + carry)`
   (keep a fractional `carry` accumulator so low rates still fire correctly).
2. For each: sample a spawn position from the emitter geometry, a direction from the
   direction rule, an energy from the spectrum. Build a packed `Particle` with `mass = 0`,
   `spin = ±1`, `charge = 0`, `velocity = c_sim · dir`, `energy = sampled`.
3. **Claims pool slots** and `queue.writeBuffer`s the new photons in (see A2.3).

Host-side is the right call: spawn geometry/direction math is trivial on the CPU, rates are
modest (tens–hundreds/sec, not per-particle), and it avoids adding a second atomic-spawning
path inside the kernel. The kernel's own emission (excite transitions) stays the only
*in-shader* spawner.

### A2.3 Sharing the pool safely (critical)
Two spawners now write the same fixed pool (base §4.6): the **kernel** (excite emission, via
atomic slot-claim) and the **host injector** (rain). They must not claim the same slots.

Cleanest split that avoids host↔GPU contention on the same atomic:

- **Partition the pool.** Reserve a host-injector sub-range `[0, R)` of the photon region for
  rain, and `[R, maxPhotons)` for kernel emission. Each spawner only ever claims within its
  own sub-range, so there's no shared atomic between CPU and GPU.
- Within the **host range**, the CPU keeps its own free-list/ring cursor (trivial — it's
  single-threaded). A simple ring buffer over `[0, R)` is enough: advance a cursor, overwrite
  the oldest if you wrap (rain is continuous; oldest photon has likely left the box anyway).
- Within the **kernel range**, the existing atomic slot-claim (base §4.6) is unchanged.
- **Absorption** (base §4.5) deactivates a photon wherever it lives — a flag flip works in
  either range. A host-range photon that gets absorbed simply frees up sooner; the ring
  cursor will pass over the inactive slot and reuse it.

> If you'd rather not partition: a single shared atomic works but means the CPU must also do
> an atomic read-modify-write into a GPU buffer each spawn, which is a mapping/sync headache.
> Partitioning sidesteps it entirely. Recommended.

### A2.4 Multiple simultaneous sources
A `PhotonSource` is small (a struct of the four params + an active flag). Keep an array of
them host-side; each tick, iterate active sources and spawn from each. This lets you run, e.g.,
"top rain + radial-inward from edges" at once. Total spawn count across all sources is capped
by the host pool range `R` (oldest-overwrite when full).

---

## A3. New state & params summary

**No change to the `Particle` struct** (base §3) — rain photons and pre-excited particles use
existing fields (`mass=0`/`energy` for photons; `excite` for seeded particles).

**New host-side state**
```
PhotonSource {
  enabled    : bool
  geometry   : enum { TopEdge, AllEdges, BoundingCircle, Point, SweptLine }
  geomParams : {...}        // e.g. point position, line endpoints
  direction  : enum { FixedVec, Inward, Outward, EdgeNormal, RandomCone }
  dirParams  : {...}        // fixed vector, cone half-angle, center point
  rate       : f32          // photons/sec (or burst size + trigger)
  spectrum   : enum { Fixed, UniformRange, Distribution }
  specParams : {...}        // energy value or range
  carry      : f32          // fractional spawn accumulator
  cursor     : u32          // ring position within host pool range
}
poolHostRange : u32 = R     // boundary between host and kernel photon sub-ranges
```

**New init params** (§A1.3): `preExcitedFraction`, `maxExciteSeed`, `exciteSeedBias`.

---

## A4. UI additions (extends base §7)

**Init panel (soup heat)**
- `preExcitedFraction` slider, `maxExciteSeed` stepper, `exciteSeedBias` dropdown. Take
  effect on Reseed.

**Photon Rain panel (new)**
- **Add source** button → creates a `PhotonSource` row.
- Per source row: enable toggle, **geometry** dropdown, **direction** dropdown, **rate**
  slider (+ steady/burst mode, with a "fire burst" button in burst mode), **energy/spectrum**
  controls, and a remove button.
- **Presets** dropdown that fills a source with the named patterns from §A2.1
  (Top Rain, All Sides Inward, Radial Burst, Curtain) as one-click starting points.
- Live count readout: active host-range photons vs `R` (so you can see when rain saturates
  the pool).

---

## A5. Build phases (extends base §9)

Slot these after base phase 7 (Photons):

- **7a. Pre-excited soup** — add seeding to `init.ts` (§A1.2) + the three init params.
  Reseed and confirm a visible emission burst as seeded particles relax. (Depends only on
  base §4.5 emission already working.)
- **7b. Host injector + pool partition** — split the photon pool into host/kernel ranges
  (§A2.3), implement the ring-cursor host spawner with one hardcoded source (top rain).
  Verify rain photons render (glyph, §5.4) and get absorbed without colliding with kernel-
  emitted photons.
- **7c. Source parameterization + UI** — generalize to the `PhotonSource` struct (§A3),
  add the multi-source array (§A2.4) and the Rain panel + presets (§A4).

---

## A6. Open tuning questions (extends base §10)

- `preExcitedFraction` × `maxExciteSeed` for an opening burst that's lively but not blinding.
- Host pool range `R` vs `maxPhotons`: too small and rain starves kernel emission of slots
  (or vice-versa); size each to its expected demand.
- Rain `rate` vs `r_capture` (base): high rain rate + large capture radius can pump energy
  into the soup faster than it radiates — useful for "heating the soup with light," but can
  run away. Worth a total-energy readout to watch the balance.
- Whether rain photons should be allowed to *ionize* (free a bound electron on absorption) or
  only excite — the base absorption channel (§4.5) already supports both; rain just makes it
  frequent enough to matter.
