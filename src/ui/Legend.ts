// Live color-mode legend (companion to spec §5.3). Mirrors the exact color
// formulas in render/particle.wgsl so the swatches/scales match what's drawn.
// Categorical modes get swatches; scalar modes (KE, mass) get a gradient bar
// with a numeric scale.

import { COLORS, COLOR_MODES, type Vec2 } from "../state/constants";
import { LABEL_INFO } from "../state/labels";

type RGB = [number, number, number];

const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
const frac = (x: number) => x - Math.floor(x);

/** Matches hsv2rgb() in shaderChunks.ts. */
function hsv2rgb(h: number, s: number, v: number): RGB {
  const comp = (k: number) => {
    const p = Math.abs(frac(h + k / 6) * 6 - 3);
    const c = clamp01(p - 1);
    return v * (1 + (c - 1) * s);
  };
  return [comp(5), comp(3), comp(1)];
}

const mix = (a: RGB, b: RGB, t: number): RGB => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];

const css = (c: RGB) =>
  `rgb(${Math.round(clamp01(c[0]) * 255)}, ${Math.round(
    clamp01(c[1]) * 255,
  )}, ${Math.round(clamp01(c[2]) * 255)})`;

const GREY: RGB = [0.55, 0.57, 0.62];

// --- Color formulas mirrored from particle.wgsl ---------------------------
function colorChargeRGB(color: Vec2): RGB {
  if (Math.hypot(color[0], color[1]) < 0.05) return GREY;
  const h = Math.atan2(color[1], color[0]) / (2 * Math.PI) + 0.5;
  return hsv2rgb(h, 0.85, 1.0);
}
const kePos: RGB = [0.95, 0.35, 0.35];
const keNeg: RGB = [0.35, 0.55, 0.95];
const spinUp: RGB = [0.95, 0.78, 0.3];
const spinDown: RGB = [0.45, 0.8, 0.95];
const massLo: RGB = [0.3, 0.3, 0.35];
const massHi: RGB = [0.95, 0.9, 0.8];

function keRGB(t: number): RGB {
  return hsv2rgb((1 - t) * 0.66, 0.9, 0.6 + 0.4 * t);
}
/** Matches energyToRgb() in shaderChunks.ts (photon capsule color). */
function photonRGB(t: number): RGB {
  return hsv2rgb(0.72 * t, 0.9, 1.0);
}
function massRGB(s: number): RGB {
  return mix(massLo, massHi, clamp01(s));
}
/** Matches the excitation case in particle.wgsl. */
function excitRGB(t: number): RGB {
  return hsv2rgb((1 - clamp01(t)) * 0.66, 0.9, 0.6 + 0.4 * clamp01(t));
}

function gradientCss(sample: (t: number) => RGB, steps = 12): string {
  const stops: string[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    stops.push(`${css(sample(t))} ${(t * 100).toFixed(0)}%`);
  }
  return `linear-gradient(to right, ${stops.join(", ")})`;
}

interface Item {
  color: RGB;
  label: string;
}

export class Legend {
  private readonly el: HTMLElement;
  private lastMode = -1;

  constructor() {
    this.el = document.getElementById("legend") as HTMLElement;
  }

  /** Rebuild only when the mode changes (cheap to call every frame). */
  update(colorMode: number): void {
    if (colorMode === this.lastMode) return;
    this.lastMode = colorMode;
    this.el.innerHTML = this.render(colorMode);
  }

  /**
   * Keep the centered legend clear of the bottom-left stats panel: default to
   * vertically centered, but if the legend's bottom would overlap #stats-panel,
   * pin it just above the stats panel instead. Cheap; safe to call every frame.
   */
  reflow(): void {
    // Reset to centered, then measure.
    this.el.style.top = "50%";
    this.el.style.bottom = "auto";
    this.el.style.transform = "translateY(-50%)";
    const stats = document.getElementById("stats-panel");
    if (!stats) return;
    const sr = stats.getBoundingClientRect();
    const lr = this.el.getBoundingClientRect();
    if (lr.bottom > sr.top - 8) {
      this.el.style.top = "auto";
      this.el.style.transform = "none";
      this.el.style.bottom = `${Math.round(window.innerHeight - sr.top + 8)}px`;
    }
  }

  private swatchRows(items: Item[]): string {
    return items
      .map(
        (it) =>
          `<div class="legend-row"><span class="legend-swatch" style="background:${css(
            it.color,
          )}"></span><span>${it.label}</span></div>`,
      )
      .join("");
  }

  private bar(
    sample: (t: number) => RGB,
    ticks: string[],
    note?: string,
  ): string {
    const tickHtml = ticks.map((t) => `<span>${t}</span>`).join("");
    return (
      `<div class="legend-bar" style="background:${gradientCss(sample)}"></div>` +
      `<div class="legend-ticks">${tickHtml}</div>` +
      (note ? `<div class="legend-note">${note}</div>` : "")
    );
  }

  private render(mode: number): string {
    const name = COLOR_MODES[mode] ?? "?";
    const title = `<div class="legend-title">Color: ${name}</div>`;
    let body = "";

    switch (mode) {
      case 0: // colorCharge
        body = this.swatchRows([
          { color: colorChargeRGB(COLORS.R), label: "R (red)" },
          { color: colorChargeRGB(COLORS.G), label: "G (green)" },
          { color: colorChargeRGB(COLORS.B), label: "B (blue)" },
          { color: colorChargeRGB(COLORS.Rbar), label: "R\u0304 (anti-red)" },
          { color: colorChargeRGB(COLORS.Gbar), label: "G\u0304 (anti-green)" },
          { color: colorChargeRGB(COLORS.Bbar), label: "B\u0304 (anti-blue)" },
          { color: GREY, label: "colorless (leptons)" },
        ]);
        body +=
          `<div class="legend-note">hue = angle of the SU(3) color vector</div>`;
        break;
      case 1: // electricCharge
        body = this.swatchRows([
          { color: kePos, label: "positive (+\u2154 up, +\u2153)" },
          { color: keNeg, label: "negative (\u2212\u2153 down, \u22121 e)" },
          { color: GREY, label: "neutral (0)" },
        ]);
        break;
      case 2: // spin
        body = this.swatchRows([
          { color: spinUp, label: "spin up (+\u00bd)" },
          { color: spinDown, label: "spin down (\u2212\u00bd)" },
        ]);
        break;
      case 3: // speed / KE
        body = this.bar(
          keRGB,
          ["0", "40", "\u226580"],
          "kinetic energy \u00bdmv\u00b2 (temperature)",
        );
        break;
      case 4: // mass
        body = this.bar(
          massRGB,
          ["0", "0.6", "1.2"],
          "mass; dot radius \u221d \u221amass",
        );
        break;
      case 5: // excitation
        body =
          this.swatchRows([{ color: GREY, label: "ground state (0)" }]) +
          this.bar(
            excitRGB,
            ["1", "", "max"],
            "excitation level (more = hotter)",
          );
        break;
      case 6: // label (classifier output)
        body =
          this.swatchRows(
            LABEL_INFO.filter((l) => l.id !== 0).map((l) => ({
              color: l.color as RGB,
              // Show the on-canvas short notation next to the full name so the
              // legend and the floating overlay tags read the same.
              label:
                `<b style="display:inline-block;min-width:1.8em;font-family:ui-monospace,Menlo,Consolas,monospace">${l.tag}</b> ` +
                l.name,
            })),
          ) +
          `<div class="legend-note">bold = on-canvas tag; dimmed = not yet stable</div>`;
        break;
      default:
        body = `<div class="legend-note">\u2014</div>`;
        break;
    }
    // Photons are always colored by energy (independent of the matter color
    // mode), so show their gradient on every legend.
    const photons =
      `<div class="legend-title">Photons (capsules)</div>` +
      this.bar(photonRGB, ["low", "", "high"], "energy \u2192 wavelength/hue");

    return title + body + photons;
  }
}
