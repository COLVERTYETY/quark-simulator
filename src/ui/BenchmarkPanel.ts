// Scenario inspection + tuned-params loading panel. Parameter search now runs
// headlessly (`npm run optimize`), so this panel no longer runs the suite; it
// lets you load a scenario to watch live and apply a tuned-params.json (the
// optimizer's output) onto the live simulation + classifier.

import GUI from "lil-gui";
import type { Params } from "../state/uniforms";
import { SCENARIOS, type Scenario, type ScenarioEval } from "../sim/scenarios";
import type { TunedParams } from "../sim/tuning";
import { info } from "./infoTips";

export interface BenchmarkHooks {
  loadScenario(s: Scenario): void;
  /** Apply a tuned-params export onto live Params + classifier, then refresh GUI. */
  loadTuned(data: TunedParams): void;
}

export class BenchmarkPanel {
  private readonly el: HTMLDivElement;
  private lastVerdict = "";
  private status = "";

  constructor(
    _params: Params,
    parent: GUI,
    private readonly hooks: BenchmarkHooks,
  ) {
    this.el = document.createElement("div");
    this.el.id = "benchmark-panel";
    this.el.style.cssText = [
      "position:fixed",
      "top:54px",
      "left:12px",
      "z-index:25",
      "width:250px",
      "max-height:52vh",
      "overflow-y:auto",
      "display:none",
      "background:rgba(8,10,18,0.9)",
      "border:1px solid rgba(120,140,200,0.3)",
      "border-radius:8px",
      "padding:9px 11px",
      "font:11px/1.5 ui-monospace,Menlo,Consolas,monospace",
      "color:#cdd6f4",
      "backdrop-filter:blur(6px)",
    ].join(";");
    document.body.appendChild(this.el);

    const gui = parent.addFolder("Scenarios / tuned params");
    const state = { scenario: SCENARIOS[0].name };

    info(
      gui.add(state, "scenario", SCENARIOS.map((s) => s.name)).name("Scenario"),
      "A deterministic test with a known expected outcome. Load it to watch live; the live PASS/FAIL verdict is shown in the panel. Parameter search runs headless via `npm run optimize`.",
    );
    gui
      .add(
        {
          load: () => {
            const s = SCENARIOS.find((x) => x.name === state.scenario);
            if (s) this.hooks.loadScenario(s);
          },
        },
        "load",
      )
      .name("Load scenario");

    info(
      gui.add({ fetchTuned: () => void this.fetchTuned() }, "fetchTuned").name("Load tuned (file)"),
      "Fetch public/tuned-params.json (written by `npm run optimize`) and apply it to the live forces + classifier thresholds.",
    );
    gui
      .add({ pick: () => this.pickFile() }, "pick")
      .name("Load tuned (upload)");
  }

  // ---- Tuned-params loading ------------------------------------------------
  private async fetchTuned(): Promise<void> {
    this.show();
    this.setStatus("Fetching tuned-params.json...");
    try {
      const res = await fetch("/tuned-params.json", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.applyJson(await res.text(), "tuned-params.json");
    } catch (e) {
      this.setStatus(`No tuned params: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  private pickFile(): void {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "application/json,.json";
    input.onchange = () => {
      const f = input.files?.[0];
      if (f) void f.text().then((t) => this.applyJson(t, f.name));
    };
    input.click();
  }

  private applyJson(text: string, name: string): void {
    try {
      const data = JSON.parse(text) as TunedParams;
      if (!data.params || !data.classifier) throw new Error("missing params/classifier");
      this.hooks.loadTuned(data);
      const phys = data.scores?.physics;
      const lbl = data.scores?.labeling;
      this.show();
      this.setStatus(
        `Applied ${name}` +
          (phys !== undefined ? ` — physics ${phys.toFixed(3)}` : "") +
          (lbl !== undefined ? `, labeling ${lbl.toFixed(3)}` : ""),
      );
    } catch (e) {
      this.setStatus(`Bad tuned params: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  // ---- Live verdict (called from the main loop) ----------------------------
  setVerdict(name: string, ev: ScenarioEval, elapsed: number): void {
    const rows = ev.metrics
      .map((m) => `  ${m.label}: ${fmt(m.value)} (${m.target})`)
      .join("\n");
    const tag = ev.pass ? "PASS" : "FAIL";
    this.lastVerdict =
      `<b>${name}</b>  <span style="color:${ev.pass ? "#a6e3a1" : "#f38ba8"}">${tag}</span> ` +
      `score ${ev.score.toFixed(2)}  t=${elapsed.toFixed(1)}s\n${rows}`;
    this.show();
    this.flush();
  }

  clearVerdict(): void {
    this.lastVerdict = "";
    if (!this.status) this.hide();
    else this.flush();
  }

  // ---- Presentation --------------------------------------------------------
  private setStatus(text: string): void {
    this.status = text;
    this.flush();
  }

  private flush(): void {
    const parts: string[] = [];
    if (this.status) parts.push(`<div style="color:#89b4fa">${this.status}</div>`);
    if (this.lastVerdict)
      parts.push(`<pre style="margin:6px 0;white-space:pre-wrap">${this.lastVerdict}</pre>`);
    this.el.innerHTML = parts.join("");
  }

  show(): void {
    this.el.style.display = "block";
  }
  hide(): void {
    this.el.style.display = "none";
  }
}

function fmt(v: number): string {
  if (!isFinite(v)) return "inf";
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(3);
}
