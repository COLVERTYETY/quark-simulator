// lil-gui control surface (spec §7): playback, sim speed, live force sliders,
// color-mode dropdown, overlay toggles (with disabled stubs), init params, and
// the add-particle tool config. All sliders bind directly to Params, which is
// serialized into the uniform buffer each frame.

import GUI from "lil-gui";
import type { Params } from "../state/uniforms";
import type { AddParticleTool } from "./AddParticleTool";
import {
  COLOR_MODES,
  COLOR_NAMES,
  MAX_PARTICLES,
  OVERLAY_FLAGS,
  type ColorName,
} from "../state/constants";
import { PRESET_LABELS, PRESET_NAMES, type PresetName } from "../state/presets";
import { info } from "./infoTips";
import type { InitParams } from "../sim/init";

export interface SimController {
  paused: boolean;
  requestStep(): void;
  reseed(): void;
  fitView(): void;
  /** Resize the world box (full height in world units) and reframe. */
  setWorldHeight(height: number): void;
}

export class Controls {
  readonly gui: GUI;

  constructor(
    params: Params,
    initParams: InitParams,
    controller: SimController,
    addTool: AddParticleTool,
  ) {
    const gui = new GUI({ title: "Quark Soup" });
    this.gui = gui;

    // ---- Playback ----------------------------------------------------------
    const playback = gui.addFolder("Playback");
    const playState = { play: !controller.paused };
    playback
      .add(playState, "play")
      .name("Play / Pause")
      .onChange((v: boolean) => {
        controller.paused = !v;
      });
    playback.add({ step: () => controller.requestStep() }, "step").name("Step");
    info(playback.add(params, "simSpeed", 0.1, 8, 0.1).name("Sim speed"), "simSpeed");
    playback.add({ reset: () => controller.reseed() }, "reset").name("Reset / Reseed");
    playback.add({ fit: () => controller.fitView() }, "fit").name("Fit view");

    // ---- Forces (live) -----------------------------------------------------
    const forces = gui.addFolder("Forces (live)");
    info(forces.add(params, "kE", 0, 10, 0.1).name("k_e (Coulomb)"), "kE");
    info(forces.add(params, "kColor", 0, 400, 1).name("κ_color (strong)"), "kColor");
    info(forces.add(params, "rColor", 0.5, 30, 0.5).name("r_color"), "rColor");
    info(forces.add(params, "yukawaOn").name("Yukawa on"), "yukawaOn");
    info(forces.add(params, "kYuk", 0, 100, 1).name("k_yuk"), "kYuk");
    info(forces.add(params, "r0", 0.5, 20, 0.5).name("r0 (Yukawa)"), "r0");
    info(forces.add(params, "kPauli", 0, 50, 0.5).name("k_pauli"), "kPauli");
    info(forces.add(params, "rPauli", 0.1, 8, 0.1).name("r_pauli"), "rPauli");
    info(forces.add(params, "eps", 0.1, 8, 0.1).name("softening ε"), "eps");
    info(forces.add(params, "damping", 0, 0.2, 0.001).name("global damping (debug)"), "damping");
    info(forces.add(params, "maxSpeed", 1, 200, 1).name("max speed"), "maxSpeed");

    // ---- Performance (acceleration structure + world scale) ----------------
    const perf = gui.addFolder("Performance / scale");
    info(perf.add(params, "accel").name("Barnes-Hut accel"), "accel");
    info(perf.add(params, "theta", 0.2, 1.5, 0.05).name("opening angle θ"), "theta");
    const worldProxy = { size: Math.round(params.boxHalfY * 2) };
    info(
      perf
        .add(worldProxy, "size", 100, 1200, 20)
        .name("world size")
        .onChange((v: number) => controller.setWorldHeight(v)),
      "worldSize",
    );
    perf.close();

    // ---- Photons (emission / absorption) -----------------------------------
    const photons = gui.addFolder("Photons");
    info(photons.add(params, "cSim", 5, 200, 1).name("c_sim (speed)"), "cSim");
    info(photons.add(params, "rCapture", 0, 6, 0.1).name("capture reach"), "rCapture");
    info(photons.add(params, "emitProb", 0, 4, 0.05).name("emit rate/s"), "emitProb");
    info(photons.add(params, "energyGap", 0.1, 6, 0.1).name("energy gap"), "energyGap");
    info(photons.add(params, "maxExcite", 0, 8, 1).name("max excite"), "maxExcite");
    info(photons.add(params, "spinSelection").name("spin selection"), "spinSelection");
    photons.close();

    // ---- Rendering ---------------------------------------------------------
    const view = gui.addFolder("View");
    const colorModeProxy = { mode: COLOR_MODES[params.colorMode] };
    info(
      view
        .add(colorModeProxy, "mode", [...COLOR_MODES])
        .name("Color mode")
        .onChange((v: string) => {
          const idx = COLOR_MODES.indexOf(v as (typeof COLOR_MODES)[number]);
          params.colorMode = idx < 0 ? 0 : idx;
        }),
      "colorMode",
    );
    info(view.add(params, "particleScale", 0.2, 4, 0.1).name("Particle size"), "particleScale");

    // ---- Overlays (spec §6; stubs disabled) --------------------------------
    const overlays = gui.addFolder("Overlays");
    const overlayState = {
      particles: params.hasOverlay(OVERLAY_FLAGS.particles),
      colorField: false,
      chargeField: false,
      velocity: false,
      binding: false, // stub
      labels: params.hasOverlay(OVERLAY_FLAGS.labels),
      metaballs: false,
    };
    info(
      overlays
        .add(overlayState, "particles")
        .name("Particles")
        .onChange((v: boolean) => params.setOverlay(OVERLAY_FLAGS.particles, v)),
      "ovParticles",
    );
    info(
      overlays
        .add(overlayState, "colorField")
        .name("Color field")
        .onChange((v: boolean) => params.setOverlay(OVERLAY_FLAGS.colorField, v)),
      "ovColorField",
    );
    info(
      overlays
        .add(overlayState, "chargeField")
        .name("Charge field")
        .onChange((v: boolean) => params.setOverlay(OVERLAY_FLAGS.chargeField, v)),
      "ovChargeField",
    );
    info(
      overlays
        .add(overlayState, "velocity")
        .name("Velocity / temp")
        .onChange((v: boolean) => params.setOverlay(OVERLAY_FLAGS.velocity, v)),
      "ovVelocity",
    );
    info(
      overlays
        .add(overlayState, "metaballs")
        .name("Metaball clusters")
        .onChange((v: boolean) => params.setOverlay(OVERLAY_FLAGS.metaballs, v)),
      "ovMetaballs",
    );
    info(
      overlays
        .add(overlayState, "labels")
        .name("Identity labels")
        .onChange((v: boolean) => params.setOverlay(OVERLAY_FLAGS.labels, v)),
      "ovLabels",
    );
    // Disabled stub (architecture visible; turning on later is localized).
    overlays.add(overlayState, "binding").name("Binding (stub)").disable();

    // ---- Init params -------------------------------------------------------
    const init = gui.addFolder("Init / Soup");
    info(init.add(initParams, "n", 1, MAX_PARTICLES, 1).name("N particles"), "n");
    info(init.add(initParams, "upRatio", 0, 1, 0.01).name("up ratio"), "upRatio");
    info(init.add(initParams, "downRatio", 0, 1, 0.01).name("down ratio"), "downRatio");
    info(init.add(initParams, "electronRatio", 0, 1, 0.01).name("electron ratio"), "electronRatio");
    info(init.add(initParams, "temperature", 0, 30, 0.5).name("temperature"), "temperature");
    info(
      init.add(initParams, "preExcitedFraction", 0, 1, 0.01).name("pre-excited frac"),
      "preExcitedFraction",
    );
    info(init.add(initParams, "maxExciteSeed", 0, 8, 1).name("max excite seed"), "maxExciteSeed");
    info(
      init.add(initParams, "exciteSeedBias", ["uniform", "mild", "dramatic"]).name("excite bias"),
      "exciteSeedBias",
    );
    info(init.add(initParams, "seed", 1, 99999, 1).name("seed"), "seed");
    init.add({ reseed: () => controller.reseed() }, "reseed").name("Apply (reseed)");

    // ---- Add particle ------------------------------------------------------
    const add = gui.addFolder("Add particle");
    const addProxy = { color: addTool.colorName as ColorName };
    add
      .add(addTool, "active")
      .name("Add mode (click+drag)")
      .onChange((v: boolean) => addTool.setActive(v));
    // Preset dropdown maps human labels back to PresetName keys.
    const presetProxy = { preset: PRESET_LABELS[addTool.preset] };
    info(
      add
        .add(
          presetProxy,
          "preset",
          PRESET_NAMES.map((n) => PRESET_LABELS[n]),
        )
        .name("Preset")
        .onChange((label: string) => {
          const key = PRESET_NAMES.find((n) => PRESET_LABELS[n] === label);
          if (key) addTool.preset = key as PresetName;
        }),
      "addPreset",
    );
    info(
      add
        .add(addProxy, "color", [...COLOR_NAMES])
        .name("Color")
        .onChange((v: string) => {
          addTool.colorName = v as ColorName;
        }),
      "addColor",
    );
    info(add.add(addTool, "charge", -1, 1, 1 / 3).name("Charge"), "addCharge");
    info(add.add(addTool, "spin", { up: 0.5, down: -0.5 }).name("Spin"), "addSpin");
    info(add.add(addTool, "mass", 0.05, 2, 0.05).name("Mass"), "addMass");
    info(add.add(addTool, "excite", 0, 8, 1).name("Excitation"), "addExcite");

    init.close();
    add.close();
    overlays.close();
  }
}
