// Boundary conditions panel (Addendum B §B2 UI). Per-class wall rules for matter
// and photons plus the edge-dissipation restitution. These drive the `matter`/
// `photon` boundary uniforms consumed by forces.wgsl and photons.wgsl. Defaults
// (matter = reflect-thermal, photon = escape) come from DEFAULT_PHOTONS.

import GUI from "lil-gui";
import type { Params } from "../state/uniforms";
import type { BoundaryRule } from "../state/constants";
import { info } from "./infoTips";

const RULE_LABELS: Record<string, BoundaryRule> = {
  "Reflect (elastic)": "reflect",
  "Reflect (thermal)": "reflectThermal",
  "Escape (leak)": "escape",
  Periodic: "periodic",
};

export class BoundaryPanel {
  readonly gui: GUI;

  constructor(params: Params, parent?: GUI) {
    const gui = parent ? parent.addFolder("Boundaries") : new GUI({ title: "Boundaries" });
    this.gui = gui;

    info(gui.add(params, "matterBoundary", RULE_LABELS).name("Matter walls"), "matterBoundary");
    info(gui.add(params, "photonBoundary", RULE_LABELS).name("Photon walls"), "photonBoundary");
    info(
      gui.add(params, "restitution", 0, 1, 0.01).name("Restitution (thermal)"),
      "restitution",
    );
  }
}
