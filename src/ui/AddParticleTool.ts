// Add-particle tool (spec §7). When active, click to place a particle and drag to
// set its initial velocity; writes one packed Particle into the storage buffer at
// index N via Simulation.addParticle (which does the queue.writeBuffer + N bump).

import type { Camera } from "./Camera";
import type { Simulation } from "../sim/Simulation";
import { COLORS, type ColorName } from "../state/constants";
import { buildPreset, type PresetName } from "../state/presets";
import type { Params } from "../state/uniforms";

export class AddParticleTool {
  active = false;
  preset: PresetName = "hydrogen";
  charge = 2 / 3;
  colorName: ColorName = "R";
  spin = 0.5;
  mass = 1.0;
  excite = 0; // initial excitation level applied to every spawned particle

  private dragging = false;
  private startWorld: [number, number] = [0, 0];

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly camera: Camera,
    private readonly sim: Simulation,
    private readonly params: Params,
  ) {
    canvas.addEventListener("pointerdown", this.onDown);
    window.addEventListener("pointermove", this.onMove);
    window.addEventListener("pointerup", this.onUp);
  }

  setActive(on: boolean): void {
    this.active = on;
    // Suppress camera panning while placing particles.
    this.camera.panEnabled = !on;
    this.canvas.style.cursor = on ? "crosshair" : "default";
  }

  private onDown = (e: PointerEvent): void => {
    if (!this.active || e.button !== 0) return;
    this.dragging = true;
    this.startWorld = this.camera.screenToWorld(e.clientX, e.clientY);
  };

  private onMove = (_e: PointerEvent): void => {
    // Velocity is derived on release from start->end; no live preview needed.
  };

  private onUp = (e: PointerEvent): void => {
    if (!this.active || !this.dragging) return;
    this.dragging = false;
    const end = this.camera.screenToWorld(e.clientX, e.clientY);
    // Drag vector sets the group's initial (COM) velocity (scaled gentle).
    const vel: [number, number] = [
      (end[0] - this.startWorld[0]) * 1.5,
      (end[1] - this.startWorld[1]) * 1.5,
    ];

    if (this.preset === "custom") {
      const c = COLORS[this.colorName];
      this.sim.addParticle({
        pos: this.startWorld,
        vel,
        color: [c[0], c[1]],
        charge: this.charge,
        mass: this.mass,
        spin: this.spin,
        excite: this.excite,
      });
      return;
    }

    // Composite preset: expand into constituents and spawn each, stamping the
    // chosen excitation level onto every constituent.
    const parts = buildPreset(this.preset, this.startWorld, vel, {
      kE: this.params.kE,
      eps: this.params.eps,
    });
    for (const p of parts) this.sim.addParticle({ ...p, excite: this.excite });
  };
}
