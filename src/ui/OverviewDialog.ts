// "Overview" modal: a guided, math-aware explanation of the whole simulation.
// Self-contained (no MathJax dependency) — formulas use Unicode + <sup>/<sub>.
// A floating button toggles it; click-backdrop or Esc closes.

export class OverviewDialog {
  private readonly backdrop: HTMLDivElement;

  constructor() {
    injectStyles();

    const btn = document.createElement("button");
    btn.id = "overview-btn";
    btn.textContent = "? Overview";
    btn.onclick = () => this.open();
    document.body.appendChild(btn);

    this.backdrop = document.createElement("div");
    this.backdrop.id = "overview-backdrop";
    this.backdrop.addEventListener("click", (e) => {
      if (e.target === this.backdrop) this.close();
    });

    const modal = document.createElement("div");
    modal.id = "overview-modal";
    modal.innerHTML = CONTENT;

    const close = document.createElement("button");
    close.id = "overview-close";
    close.textContent = "×";
    close.onclick = () => this.close();
    modal.appendChild(close);

    this.backdrop.appendChild(modal);
    document.body.appendChild(this.backdrop);

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this.close();
    });
  }

  open(): void {
    this.backdrop.style.display = "flex";
  }
  close(): void {
    this.backdrop.style.display = "none";
  }
}

function injectStyles(): void {
  if (document.getElementById("overview-styles")) return;
  const s = document.createElement("style");
  s.id = "overview-styles";
  s.textContent = `
    #overview-btn {
      position:fixed; top:10px; left:50%; transform:translateX(-50%);
      z-index:30; cursor:pointer; padding:6px 14px; border-radius:6px;
      background:#89b4fa; color:#0b0e16; border:none;
      font:700 12px ui-monospace,Menlo,Consolas,monospace;
      box-shadow:0 2px 10px rgba(0,0,0,0.4);
    }
    #overview-btn:hover { background:#a6c8ff; }
    #overview-backdrop {
      position:fixed; inset:0; z-index:1000; display:none;
      align-items:center; justify-content:center;
      background:rgba(3,5,10,0.72); backdrop-filter:blur(3px);
    }
    #overview-modal {
      position:relative; width:min(820px,92vw); max-height:88vh; overflow-y:auto;
      background:#0b0e16; color:#cdd6f4; border:1px solid rgba(120,140,200,0.35);
      border-radius:12px; padding:26px 30px;
      box-shadow:0 20px 60px rgba(0,0,0,0.6);
      font:13px/1.65 ui-monospace,Menlo,Consolas,monospace;
    }
    #overview-close {
      position:absolute; top:12px; right:14px; cursor:pointer;
      width:30px; height:30px; border-radius:6px; border:1px solid #39406a;
      background:#1e2233; color:#cdd6f4; font-size:18px; line-height:1;
    }
    #overview-close:hover { background:#2a3050; }
    #overview-modal h1 { font-size:20px; margin:0 0 4px; color:#89b4fa; }
    #overview-modal h2 {
      font-size:15px; margin:22px 0 8px; color:#a6c8ff;
      border-bottom:1px solid rgba(120,140,200,0.2); padding-bottom:4px;
    }
    #overview-modal h3 { font-size:13px; margin:14px 0 4px; color:#f9e2af; }
    #overview-modal p { margin:6px 0; color:#bac2de; }
    #overview-modal ul { margin:6px 0; padding-left:20px; color:#bac2de; }
    #overview-modal li { margin:3px 0; }
    #overview-modal code {
      background:#181c2a; color:#94e2d5; padding:1px 5px; border-radius:4px;
    }
    #overview-modal .eq {
      display:block; background:#11141f; border-left:3px solid #89b4fa;
      padding:8px 12px; margin:8px 0; color:#cdd6f4; border-radius:0 4px 4px 0;
      overflow-x:auto;
    }
    #overview-modal .muted { color:#8088a0; font-size:12px; }
    #overview-modal .tag {
      display:inline-block; padding:0 6px; border-radius:4px; font-size:11px;
      background:#1e2233; border:1px solid #39406a; margin-right:4px;
    }
  `;
  document.head.appendChild(s);
}

const CONTENT = /* html */ `
  <h1>Quark Soup — how it works</h1>
  <p>You're looking at a little 2D universe. Three hundred-odd particles carry a
  handful of charges and bump around under a few forces — and out of that, with no
  scripting and no hardcoded "this is a proton" anywhere, <b>structure assembles
  itself</b>: quarks confine into protons and neutrons, electrons fall into orbits
  and make atoms, nuclei clump together, and the whole soup glows as it cools by
  shedding light. Every particle is just a bag of numbers; what it <i>is</i> gets
  read off the screen afterwards, never written down.</p>
  <p class="muted">A caveat up front: this is a <b>caricature</b>, not the Standard
  Model. It's 2D, classical, and the constants are hand-tuned for things to look
  right rather than derived from anything. But the qualitative stories — confinement,
  colorless bound states, atomic orbits, radiative cooling — are real consequences
  of the rules below, and that's the fun of it. The whole thing runs in WebGPU
  compute shaders, so all the physics happens on your graphics card.</p>
  <p class="muted">The default scene drops a warm random soup <i>plus</i> one
  hydrogen atom at the center (watch its <code>H</code> tag), with photon rain
  switched off so things stay legible. Reset/Reseed regenerates it.</p>

  <h2>1. What a particle is</h2>
  <p>Each particle is a 48-byte record with: position <code>r</code>, velocity
  <code>v</code>, a 2D <b>color</b> vector <code>c</code>, electric charge
  <code>q</code>, mass <code>m</code>, spin <code>s = ±½</code>, an integer
  <b>excitation</b> level, and a "kind" (matter or photon). That's the entire DNA of
  a particle — there is no type field.</p>
  <p>The clever bit is <b>color</b>. Real quarks carry an SU(3) color charge; we flatten
  that onto a 2D plane where the three colors (R, G, B) are unit vectors 120° apart,
  the anticolors are their negatives, and leptons (electrons) sit at the origin
  <code>c = (0,0)</code>. A clump is <b>colorless</b> when its color vectors sum to
  roughly zero — R+G+B cancels, and so does any color+anticolor pair. That single
  geometric fact is the whole secret behind why quarks only ever appear in threes
  (baryons) or color–anticolor pairs (mesons).</p>

  <h2>2. The four forces</h2>
  <p>Every step, the compute kernel sums the force on each particle from the others.
  By default it uses an accelerated O(N&nbsp;log&nbsp;N) solver: a <em>uniform grid</em>
  for the fast-decaying short-range forces (color, Pauli, Yukawa) and a <em>Barnes-Hut
  multipole tree</em> for long-range Coulomb — distant clumps of charge are summarized
  by their total charge plus a dipole, while nearby cells are summed exactly. Flip
  <em>Barnes-Hut accel</em> off (Performance panel) to fall back to the exact brute-force
  O(N²) all-pairs loop and compare. A softening term <code>ε</code> sits in the
  denominators so nothing blows up when two particles momentarily overlap.</p>

  <h3>Coulomb — electricity</h3>
  <span class="eq">F_e = k_e · q_i q_j · r̂ / (r² + ε²)</span>
  <p>The familiar inverse-square law: like charges repel, opposites attract. We keep
  it deliberately weak (<code>k_e ≈ 1</code>) so it shapes orbits and ionization but
  never overpowers the strong force inside a nucleon.</p>

  <h3>Color — the strong force <span class="tag">dominant</span></h3>
  <span class="eq">F_c = −κ_color · (c_i · c_j) · w(r) · r̂,&nbsp;&nbsp; w(r) = e^(−r / r_color)</span>
  <p>The star of the show, about 100× stronger than Coulomb (<code>κ_color ≈ 120</code>).
  The dot product <code>c_i·c_j</code> does the magic: a color and its anticolor (dot
  &lt; 0) <i>attract</i>, two identical colors (dot &gt; 0) <i>repel</i>, and three
  different colors all attract pairwise — so quarks snap into colorless triplets or
  pairs and then sit happily. The exponential <code>w(r)</code> means the pull dies off
  past <code>r_color</code>: our cartoon of <b>confinement</b> (you can't pull a lone
  quark far away cheaply).</p>

  <h3>Residual nuclear — Yukawa <span class="tag">optional</span></h3>
  <span class="eq">F_y = −k_yuk · e^(−r / r₀) / r · r̂&nbsp;&nbsp;(only between colorless, massive pairs)</span>
  <p>Once quarks are bound into colorless nucleons, a faint leftover attraction between
  <i>whole</i> nucleons lets them stick into nuclei — the same way the residual strong
  force binds real protons and neutrons despite their electric repulsion. It's off by
  default; switch <b>Yukawa on</b> to grow deuterons and alphas.</p>

  <h3>Pauli exclusion</h3>
  <span class="eq">F_p = −k_pauli · r̂ / (r² + ε²)&nbsp;&nbsp;(same spin AND same charge, within r_pauli)</span>
  <p>A short, hard shove between identical fermions that get too close — our stand-in
  for the exclusion principle. It's what gives matter "volume" and stops everything
  collapsing to a point. (Notice it's gated on spin, which is exactly what the spin
  selection rule below plays with.)</p>

  <h2>3. Moving things forward</h2>
  <p>We advance with <b>semi-implicit (symplectic) Euler</b> at timestep
  <code>dt = baseDt × simSpeed</code>:</p>
  <span class="eq">v ← clamp(v + (F/m)·dt, maxSpeed);&nbsp;&nbsp; r ← r + v·dt</span>
  <p>Updating velocity <i>before</i> position (the "semi-implicit" part) conserves
  energy far better than naive Euler over long runs — orbits stay orbits instead of
  spiraling out. <code>maxSpeed</code> is a crude speed-of-light guard against a stiff
  force + big <code>dt</code> launching a particle to infinity. On the GPU we use
  <b>ping-pong buffers</b>: read from buffer A, write buffer B, then swap, so thousands
  of threads never read and write the same slot at once.</p>

  <h2>4. Light: excitation, emission &amp; absorption</h2>
  <p>Photons are massless streaks (drawn as velocity-aligned capsules, tinted by
  energy → wavelength) that fly dead straight at <code>c_sim</code>. They live in
  their own pool, split between a host "photon rain" injector and the photons the
  kernel itself emits.</p>
  <ul>
    <li><b>Absorption:</b> a photon that comes within <code>(radius + capture reach)</code>
      of a particle is swallowed, bumping that particle's excitation level by one (energy
      goes into an internal reservoir, not straight to heat).</li>
    <li><b>Emission:</b> an excited particle relaxes one level with probability
      <code>emitProb·dt</code>, launching a photon of energy <code>energyGap</code> just
      ahead of itself so it doesn't instantly re-eat it.</li>
  </ul>
  <p><b>Spin selection rule.</b> Optionally (on by default) we enforce a little angular-
  momentum bookkeeping at the emit/absorb "vertex": a photon carries spin ±1, so it can
  only be absorbed if it flips the particle's spin the right way, and an emitted photon
  carries off exactly the spin the emitter sheds. It's a cheap <i>constraint check</i>,
  not a force — but it makes which transitions actually fire feel less arbitrary, the
  way real selection rules forbid certain atomic transitions. Toggle it under Photons.</p>
  <p>Because photons usually <b>escape</b> at the walls, light is the soup's main energy
  sink: matter heats up by absorbing, then cools by radiating energy out of the box —
  exactly how real matter loses heat.</p>

  <h2>5. Walls &amp; the energy ledger</h2>
  <p>Boundaries are per-class. Matter defaults to <b>thermal reflect</b> (inelastic;
  each bounce keeps a fraction <code>restitution</code> of the normal velocity, so the
  edge slowly bleeds heat), photons default to <b>escape</b>. You can also pick elastic
  reflect or periodic wrap for either. There's no global friction by default —
  dissipation is meant to be physical (walls and radiation).</p>
  <p>We keep an honest energy ledger so you can sanity-check conservation in the Stats
  panel: kinetic + potential + internal (excitation) energy, plus everything that has
  <code>radiated</code> away, <code>escaped</code> as matter leaving the box, and a
  <code>leaked</code> bucket that catches the few places the model would otherwise
  silently lose energy (the excitation cap, an overwritten photon slot). The total
  should stay flat when nothing leaves.</p>

  <h2>6. Reading off what formed (the classifier)</h2>
  <p>A few times a second, a read-only pass copies the particle buffer to the CPU and
  <i>infers</i> identities — it never feeds back into the physics:</p>
  <ul>
    <li>Group nearby quarks (within <code>quark bond r</code>) with a grid + union-find.</li>
    <li>Test each group for colorlessness (|Σc| &lt; <code>colorless eps</code>) and add up
      its charge → <b>proton</b> (+1), <b>antiproton</b> (−1), <b>neutron</b> (0),
      <b>meson</b> (a colorless pair), or a generic <b>baryon</b>.</li>
    <li>Capture electrons within <code>atom radius</code> of a nucleus → an <b>atom</b>
      (neutral) or an <b>ion</b> (left-over charge). Lone leptons read as
      <b>electron</b> or <b>positron</b> by sign.</li>
    <li>Bigger colorless quark clumps → <b>nucleus</b>, specialized to <b>deuteron</b> (2
      nucleons) and <b>alpha</b> / helium (4).</li>
    <li>Track groups across snapshots; one that keeps the same membership for
      <code>stable time</code> is flagged <b>stable</b> (bright tag; flickering ones are dim).</li>
  </ul>
  <p>This drives the <b>label</b> color mode and the floating tags
  (<code>p+ p̄ n H He d α π e± ion q</code>) that glide along with their cluster between
  updates. The legend (left edge, in label mode) lists every tag and its meaning.</p>

  <h2>7. The overlays</h2>
  <ul>
    <li><b>Particles</b> — crisp antialiased SDF dots; size hints at mass.</li>
    <li><b>Color / charge fields</b> — heatmaps of the local color or electric field, so
      you can see where charge piles up and how it screens.</li>
    <li><b>Velocity / temp</b> — tints by motion, a quick read on local temperature.</li>
    <li><b>Metaballs</b> — every particle deposits a smooth blob into a density field and a
      threshold draws the merged contour, so tightly bound clusters fuse into single
      rounded shapes while loose gas stays faint. A "where is matter <i>clumped</i>?"
      phase map rather than individual dots.</li>
    <li><b>Identity labels</b> — the classifier tags above.</li>
  </ul>

  <h2>8. What's honest, and what we fake</h2>
  <p>Worth knowing where the toy stops being literal:</p>
  <ul>
    <li><b>2D &amp; classical.</b> No quantum amplitudes, no wavefunctions, no path
      integrals — just Newton's laws with invented forces. Real color is SU(3) in 3D;
      ours is a 2D vector whose dot product happens to reward colorlessness.</li>
    <li><b>Tuned, not derived.</b> Every constant (<code>κ_color</code>, masses,
      <code>energyGap</code>…) is chosen so the demo behaves, not from measurement. The
      "calibration" tooling just searches for values that make known setups look right.</li>
    <li><b>Forces, not fields.</b> The strong force is a smooth pairwise pull, so true
      confinement (a flux tube whose energy grows with distance, eventually snapping into
      new quarks) doesn't happen — pull two quarks apart and they just drift, they don't
      hadronize.</li>
    <li><b>Excitation is a counter</b>, not a spectrum of orbital levels; photon energies
      are basically one gap. So "atoms" glow, but there are no real spectral lines.</li>
    <li><b>Identity is a heuristic.</b> The classifier guesses from distance, color sum and
      charge with adjustable thresholds; near a phase boundary it can flicker or mislabel.
      That's a feature to poke at, not a ground truth.</li>
  </ul>

  <h2>9. Things to try</h2>
  <ul>
    <li>Set color mode to <b>label</b> and just watch the default scene: the central
      <code>H</code> atom, and whatever the soup condenses into.</li>
    <li>Turn on <b>Add mode</b> and drag-spawn a <b>Proton</b> — give it a flick and see
      the <code>uud</code> triplet hold together as it flies.</li>
    <li>Crank <b>κ_color</b> down toward <code>k_e</code> and watch hadrons dissolve;
      crank it back up and they snap together again. Where's the threshold?</li>
    <li>Switch <b>Yukawa on</b> and spawn an <b>Alpha</b> or <b>Helium</b> — does the
      nucleus survive the protons' mutual repulsion? Nudge <code>k_yuk</code>.</li>
    <li>Spawn a <b>Hydrogen</b> with a high <b>Excitation</b> value and watch it shed
      photons as it relaxes; flip the <b>spin selection</b> rule on/off and see how the
      emission pattern changes.</li>
    <li>Enable <b>Photon Rain</b> to heat the soup, then open <b>Stats</b> and watch
      <code>radiated</code> climb as it cools — and check that total energy stays flat.</li>
    <li>Toggle <b>Metaballs</b> to read clustering as a density field, and the
      <b>color/charge field</b> overlays to see screening.</li>
    <li>Switch the matter wall to <b>periodic</b> for a boundary-free box, or
      <b>elastic reflect</b> to stop the edges from stealing energy.</li>
  </ul>
  <p class="muted">Hover the small "i" badges next to any control for a one-line
  explanation of that knob. Mouse wheel zooms, drag pans, "Fit view" reframes.</p>
`;
