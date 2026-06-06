// Photon rain control panel (Addendum A §A2 UI). Edits the host injector's
// primary source, offers the four spec presets, a one-shot burst, and a live
// host-photon readout. Kept as its own lil-gui panel docked under the main one.

import GUI from "lil-gui";
import {
  defaultSource,
  type PhotonInjector,
  type PhotonSource,
  type SourceGeometry,
} from "../sim/PhotonInjector";
import { info } from "./infoTips";

type PresetName = "Top Rain" | "All Sides Inward" | "Radial Burst" | "Curtain";

const PRESETS: Record<PresetName, Partial<PhotonSource> & { geometry: SourceGeometry }> = {
  "Top Rain": { geometry: "top", rate: 60, spread: 0.12 },
  "All Sides Inward": { geometry: "allSides", rate: 120, spread: 0.2 },
  "Radial Burst": { geometry: "radial", rate: 30, spread: 0, cx: 0, cy: 0 },
  Curtain: { geometry: "curtain", rate: 90, spread: 0.05, cx: 0 },
};

export class PhotonRainPanel {
  readonly gui: GUI;
  private readonly monitor = { injectedPerFrame: 0, lastInjected: 0 };

  constructor(
    private readonly injector: PhotonInjector,
    parent?: GUI,
  ) {
    const gui = parent ? parent.addFolder("Photon Rain") : new GUI({ title: "Photon Rain" });
    this.gui = gui;

    const src = this.primary();

    const presetProxy = { preset: "Top Rain" as PresetName };
    info(
      gui
        .add(presetProxy, "preset", Object.keys(PRESETS))
        .name("Preset")
        .onChange((name: PresetName) => {
          Object.assign(this.primary(), PRESETS[name]);
          this.refreshControllers();
        }),
      "rainPreset",
    );

    info(gui.add(src, "enabled").name("Enabled").listen(), "rainEnabled");
    info(gui.add(src, "rate", 0, 600, 1).name("Rate (γ/s)").listen(), "rainRate");
    info(gui.add(src, "energyMin", 0.1, 6, 0.1).name("Energy min").listen(), "rainEnergyMin");
    info(gui.add(src, "energyMax", 0.1, 6, 0.1).name("Energy max").listen(), "rainEnergyMax");
    info(gui.add(src, "spread", 0, 1.57, 0.01).name("Angle spread").listen(), "rainSpread");
    info(gui.add(src, "cx", -1, 1, 0.01).name("Center x").listen(), "rainCx");
    info(gui.add(src, "cy", -1, 1, 0.01).name("Center y").listen(), "rainCy");

    gui
      .add({ burst: () => this.injector.burstNow(300) }, "burst")
      .name("Burst (300 γ)");

    const readout = gui.addFolder("Readout");
    readout.add(this.monitor, "injectedPerFrame").name("γ / frame").listen().disable();
    readout.close();
  }

  private primary(): PhotonSource {
    if (this.injector.sources.length === 0) {
      this.injector.sources.push(defaultSource("top"));
    }
    return this.injector.sources[0];
  }

  /** lil-gui re-reads bound objects on its own tick, but force a redraw now. */
  private refreshControllers(): void {
    this.gui.controllersRecursive().forEach((c) => c.updateDisplay());
  }

  /** Push the latest injection count into the live readout (call each frame). */
  refresh(): void {
    this.monitor.injectedPerFrame = this.injector.lastInjected;
  }
}
