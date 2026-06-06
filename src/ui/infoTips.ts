// Hover help for controls. Adds a small "i" badge next to a lil-gui controller's
// label; hovering it shows a shared floating tooltip with a short explanation.
// Text lives in INFO, keyed by a stable id so panels stay declarative.

import type { Controller } from "lil-gui";

let tip: HTMLDivElement | null = null;

function ensureTip(): HTMLDivElement {
  if (tip) return tip;
  injectStyles();
  tip = document.createElement("div");
  tip.className = "info-tip";
  document.body.appendChild(tip);
  return tip;
}

function injectStyles(): void {
  if (document.getElementById("info-tip-styles")) return;
  const s = document.createElement("style");
  s.id = "info-tip-styles";
  s.textContent = `
    .info-badge {
      display:inline-flex; align-items:center; justify-content:center;
      width:13px; height:13px; margin:0 5px 0 0; border-radius:50%;
      font:700 9px ui-monospace,Menlo,Consolas,monospace; font-style:italic;
      color:#0b0e16; background:#89b4fa; cursor:help; flex:0 0 auto;
      vertical-align:middle; user-select:none; opacity:0.7;
    }
    .info-badge:hover { opacity:1; }
    .info-tip {
      position:fixed; z-index:9999; max-width:280px; display:none;
      padding:8px 10px; border-radius:6px; pointer-events:none;
      background:rgba(12,16,28,0.97); color:#cdd6f4;
      border:1px solid rgba(120,140,200,0.4);
      box-shadow:0 6px 24px rgba(0,0,0,0.5);
      font:11px/1.5 ui-monospace,Menlo,Consolas,monospace;
    }
  `;
  document.head.appendChild(s);
}

function showTip(text: string, anchor: HTMLElement): void {
  const t = ensureTip();
  t.textContent = text;
  t.style.display = "block";
  const r = anchor.getBoundingClientRect();
  // lil-gui panels live on the right edge, so prefer showing to the left.
  const tw = t.offsetWidth;
  const th = t.offsetHeight;
  let left = r.left - tw - 10;
  if (left < 8) left = Math.min(r.right + 10, window.innerWidth - tw - 8);
  let top = r.top + r.height / 2 - th / 2;
  top = Math.max(8, Math.min(top, window.innerHeight - th - 8));
  t.style.left = `${left}px`;
  t.style.top = `${top}px`;
}

function hideTip(): void {
  if (tip) tip.style.display = "none";
}

/** Append an info badge to a lil-gui controller, by INFO key or literal text. */
export function info(ctrl: Controller, keyOrText: string): Controller {
  const text = INFO[keyOrText] ?? keyOrText;
  const host =
    (ctrl.domElement.querySelector(".name") as HTMLElement | null) ??
    ctrl.domElement;
  const badge = document.createElement("span");
  badge.className = "info-badge";
  badge.textContent = "i";
  badge.addEventListener("mouseenter", () => showTip(text, badge));
  badge.addEventListener("mouseleave", hideTip);
  // Prepend so the lil-gui ellipsis on long names never clips the badge.
  host.insertBefore(badge, host.firstChild);
  return ctrl;
}

// Plain-language explanations. Kept short; the Overview dialog has the deep dive.
export const INFO: Record<string, string> = {
  // Playback
  simSpeed:
    "Time scale. Multiplies the integration step dt = baseDt × simSpeed. Higher = faster but less accurate; very high can blow up tightly bound clusters.",
  // Forces
  kE: "Coulomb strength k_e. Scales the 1/r² electric force (like-repel, opposite-attract). Kept ~100× weaker than color so it shapes orbits and ionization without tearing nucleons apart. Raise it to make atoms tighter / ions rarer.",
  kColor:
    "Color (strong) force strength κ_color. The dominant short-range pull that binds opposite colors into colorless hadrons — it's what makes a proton hold together. Dial it down toward k_e to watch hadrons melt; back up to re-confine.",
  rColor:
    "Color interaction range. The strong pull decays as e^(−r/r_color), so beyond ~r_color quarks stop feeling each other — our stand-in for confinement falloff. Smaller = tighter, more isolated hadrons.",
  yukawaOn:
    "Toggle the residual Yukawa term: a short-range nucleon–nucleon attraction (∝ e^(−r/r0)/r) that lets colorless nucleons stick into nuclei.",
  kYuk: "Yukawa coupling strength (residual strong force between nucleons). Only active when Yukawa is on.",
  r0: "Yukawa screening length r0. Sets how quickly the residual nuclear attraction decays with distance.",
  kPauli:
    "Pauli exclusion strength. A soft repulsion between same-spin fermions that are too close, mimicking the exclusion principle so matter doesn't collapse.",
  rPauli: "Range of the Pauli repulsion. Inside this radius same-spin particles push apart.",
  eps: "Softening ε. Added to r in force denominators so two overlapping particles don't feel an infinite force (numerical stability). Acts roughly like the sim's smallest meaningful distance / Bohr radius.",
  damping:
    "Global velocity damping — a debug/quench knob that bleeds kinetic energy every step. Default 0, because real dissipation here is physical (inelastic walls + radiated photons). Crank it briefly to freeze a chaotic soup into place.",
  maxSpeed: "Speed clamp for matter (a crude speed-of-light). Stops a stiff force at large dt from launching a particle to infinity. If things explode, lower this or lower Sim speed.",
  particleScale: "Visual dot size only. Does not affect physics — purely how big particles are drawn.",
  // Performance / scale
  accel:
    "Switches the force solver from the exact O(N²) all-pairs loop to the fast O(N log N) path: a uniform grid for the short-range forces plus a Barnes-Hut multipole tree for long-range Coulomb. Turn it off to compare against the exact reference at small N; leave it on for large soups.",
  theta:
    "Barnes-Hut opening angle. A distant clump of charge is treated as a single point+dipole when its size/distance ratio is below θ. Smaller θ = more accurate (more nodes opened, slower); larger θ = faster, coarser. 0.5–0.8 is the usual sweet spot.",
  worldSize:
    "Height of the world box in sim units. Grow it to spread a bigger soup at the same density; the camera and the acceleration grid rescale automatically. The next reseed fills the new box.",
  // Photons
  cSim: "Photon speed (world units / sim-second). Photons fly dead straight at this fixed speed until absorbed or they exit the box. Much faster than matter's maxSpeed, like a real c.",
  rCapture:
    "Absorption reach added to a particle's drawn radius. A photon passing within (radius + this) gets swallowed and raises the particle's excitation. Bigger = matter catches light more eagerly.",
  emitProb: "Emission rate per second: chance (×dt) that an excited particle relaxes one level and emits a photon. Higher = brighter, faster-cooling matter.",
  energyGap: "Energy per excitation level — sets both the emitted photon's energy (its color) and the size of the absorption kick.",
  maxExcite: "Hard cap on stored excitation levels. Energy that would exceed the cap is booked to the 'leaked' ledger so totals still balance.",
  spinSelection:
    "Spin selection rule at the photon vertex. When on, absorption/emission must conserve angular momentum: a photon (spin ±1) can only be absorbed if it flips the particle's spin consistently, and emitted photons carry the spin the emitter sheds. A cheap constraint, not a force — makes which transitions fire less arbitrary.",
  // View
  colorMode:
    "How particles are tinted: color-charge hue, electric charge sign, spin, kinetic energy (temperature), mass, excitation level, or classifier 'label' — which paints each particle by the structure it's part of (proton, atom, meson, …). Label mode + the legend is the best way to 'see' what formed.",
  // Overlays
  ovParticles: "Draw the particles themselves as SDF dots.",
  ovColorField: "Heatmap of the local SU(3) color field — shows where color charge accumulates.",
  ovChargeField: "Heatmap of the local electric field from particle charges.",
  ovVelocity: "Tint/streak particles by velocity to read flow and temperature at a glance.",
  ovMetaballs:
    "Smooth density blobs: each particle adds a soft Gaussian-like splat to a field, then a threshold draws merged iso-contours. Dense, bound clusters fuse into single rounded blobs — a quick way to SEE structure/clumping rather than individual dots.",
  ovLabels:
    "Floating identity tags (p+, p̄, n, H, He, d, α, π, e±, ion, q) drawn at the centroid of each detected stable structure; tags glide with their cluster between classify ticks.",
  // Init
  n: "Number of particles created on reseed.",
  upRatio: "Fraction of the soup seeded as up quarks (charge +2⁄3).",
  downRatio: "Fraction seeded as down quarks (charge −1⁄3).",
  electronRatio: "Fraction seeded as electrons (light, charge −1, colorless).",
  temperature: "Initial velocity spread. Higher = hotter, faster-moving soup that resists binding.",
  preExcitedFraction: "Share of massive particles that start already excited (so they emit photons early).",
  maxExciteSeed: "Highest excitation level assigned at seed time.",
  exciteSeedBias: "Distribution of seeded excitation: uniform, mild (skewed low), or dramatic (a few very hot).",
  seed: "Random seed for reproducible initial conditions.",
  // Add particle
  addPreset:
    "What gets spawned on click+drag. Composite presets (Proton, Neutron, …) expand into their constituent quarks/electrons placed close enough to bind; 'Custom' uses the single-particle fields below.",
  addColor: "Color charge of the custom single particle.",
  addCharge: "Electric charge of the custom single particle.",
  addSpin: "Spin (±½) of the custom single particle — affects Pauli repulsion.",
  addMass: "Mass of the custom single particle.",
  addExcite:
    "Initial excitation level stamped on every particle you spawn (custom or preset). Excited particles emit photons as they relax to the ground state — drop a pre-excited atom to watch it glow.",
  // Boundaries
  matterBoundary:
    "Wall rule for matter: Reflect (elastic, energy-conserving), Reflect thermal (inelastic, scaled by restitution), Escape (leaves the box), or Periodic (wraps).",
  photonBoundary: "Wall rule for photons. Escape (default) lets radiation leave the system — the main energy sink.",
  restitution: "Bounciness for thermal walls: 1 = elastic, lower = more energy lost per bounce.",
  // Photon rain
  rainPreset: "Quick configurations for the host photon source (top rain, all sides, radial, curtain).",
  rainEnabled: "Turn the host photon emitter on/off.",
  rainRate: "Photons injected per second by the host source.",
  rainEnergyMin: "Lower bound of injected photon energy (random per photon).",
  rainEnergyMax: "Upper bound of injected photon energy.",
  rainSpread: "Angular spread of emission (0 = a tight beam).",
  rainCx: "Source center X, in normalized box coordinates (−1…1).",
  rainCy: "Source center Y, in normalized box coordinates (−1…1).",
  // Classifier (read-only; never feeds back into the physics)
  bondQuark: "Max distance for two quarks to count as the same cluster. Set it near your actual binding distance: too small splits real hadrons, too large fuses neighbors that aren't bound.",
  atomRadius: "Capture radius: an electron this close to a nucleus is counted as bound, turning it into an atom (or an ion if the charge doesn't balance).",
  colorEps: "Colorless threshold. A cluster whose summed color vector is shorter than this is treated as color-neutral — i.e. a legitimate hadron. Loosen it if real bound states aren't being recognized.",
  stableTime: "Seconds a cluster must keep the same membership before it's flagged 'stable' (bright tag). Lower = labels appear sooner but flicker more.",
};
