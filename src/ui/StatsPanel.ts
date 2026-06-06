// Stats page (Addendum B §B1 UI). A collapsible bottom-left panel of small-
// multiple time-series, one mini-chart per metric, drawn on a single 2D canvas.
// Owns the sample cadence (4-10 Hz) and history length; main pushes a sample
// each readout tick. Supports clear-on-reseed and CSV export.

import { SERIES, StatsHistory, type StatSample } from "./StatsHistory";
import type { Readout } from "../sim/Simulation";

const COLS = 3;
const CELL_W = 150;
const CELL_H = 76;
const PAD = 8;
const HEADER = 16;

export class StatsPanel {
  readonly history: StatsHistory;
  sampleHz = 8;
  private visible = true;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;

  constructor(history: StatsHistory) {
    this.history = history;

    const root = document.createElement("div");
    root.id = "stats-panel";
    root.style.cssText = [
      "position:fixed",
      "left:8px",
      "bottom:8px",
      "z-index:20",
      "background:rgba(8,10,18,0.86)",
      "border:1px solid rgba(120,140,200,0.25)",
      "border-radius:8px",
      "padding:8px",
      "font:11px ui-monospace,Menlo,Consolas,monospace",
      "color:#cdd6f4",
      "backdrop-filter:blur(6px)",
    ].join(";");

    const bar = document.createElement("div");
    bar.style.cssText =
      "display:flex;gap:6px;align-items:center;margin-bottom:6px;flex-wrap:wrap";
    const title = document.createElement("strong");
    title.textContent = "Stats";
    title.style.marginRight = "auto";
    bar.appendChild(title);

    const mkBtn = (label: string, fn: () => void) => {
      const b = document.createElement("button");
      b.textContent = label;
      b.style.cssText =
        "cursor:pointer;background:#1e2233;color:#cdd6f4;border:1px solid #39406a;border-radius:4px;padding:2px 6px;font:inherit";
      b.onclick = fn;
      bar.appendChild(b);
      return b;
    };

    const rate = document.createElement("select");
    for (const hz of [4, 6, 8, 10]) {
      const o = document.createElement("option");
      o.value = String(hz);
      o.textContent = `${hz}Hz`;
      if (hz === this.sampleHz) o.selected = true;
      rate.appendChild(o);
    }
    rate.style.cssText =
      "background:#1e2233;color:#cdd6f4;border:1px solid #39406a;border-radius:4px;font:inherit";
    rate.onchange = () => {
      this.sampleHz = Number(rate.value);
    };
    bar.appendChild(rate);

    const len = document.createElement("select");
    for (const n of [120, 240, 480, 960]) {
      const o = document.createElement("option");
      o.value = String(n);
      o.textContent = `${n}`;
      if (n === this.history.capacity) o.selected = true;
      len.appendChild(o);
    }
    len.style.cssText = rate.style.cssText;
    len.onchange = () => {
      this.history.capacity = Number(len.value);
    };
    bar.appendChild(len);

    mkBtn("Clear", () => {
      this.history.clear();
      this.render();
    });
    mkBtn("CSV", () => this.exportCSV());
    const toggle = mkBtn("Hide", () => {});

    root.appendChild(bar);

    const canvas = document.createElement("canvas");
    const rows = Math.ceil(SERIES.length / COLS);
    const cssW = COLS * CELL_W + (COLS + 1) * PAD;
    const cssH = rows * (CELL_H + PAD) + PAD;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.style.display = "block";
    this.canvas = canvas;
    const ctx = canvas.getContext("2d")!;
    ctx.scale(dpr, dpr);
    this.ctx = ctx;
    root.appendChild(canvas);

    toggle.onclick = () => {
      this.visible = !this.visible;
      canvas.style.display = this.visible ? "block" : "none";
      toggle.textContent = this.visible ? "Hide" : "Show";
    };

    document.body.appendChild(root);
    this.render();
  }

  get sampleIntervalMs(): number {
    return 1000 / this.sampleHz;
  }

  push(r: Readout, nowMs: number, sV: number, sX: number): void {
    this.history.push(r, nowMs, sV, sX);
    if (this.visible) this.render();
  }

  clear(): void {
    this.history.clear();
    this.render();
  }

  private exportCSV(): void {
    const csv = this.history.toCSV();
    if (!csv) return;
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `quark-soup-stats-${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  private render(): void {
    const ctx = this.ctx;
    const w = this.canvas.width / (Math.min(window.devicePixelRatio || 1, 2));
    const h = this.canvas.height / (Math.min(window.devicePixelRatio || 1, 2));
    ctx.clearRect(0, 0, w, h);

    SERIES.forEach((def, idx) => {
      const col = idx % COLS;
      const row = Math.floor(idx / COLS);
      const x = PAD + col * (CELL_W + PAD);
      const y = PAD + row * (CELL_H + PAD);
      this.drawCell(x, y, def.label, def.color, def.key);
    });
  }

  private drawCell(
    x: number,
    y: number,
    label: string,
    color: string,
    key: keyof StatSample,
  ): void {
    const ctx = this.ctx;
    ctx.fillStyle = "rgba(255,255,255,0.03)";
    ctx.fillRect(x, y, CELL_W, CELL_H);
    ctx.strokeStyle = "rgba(120,140,200,0.18)";
    ctx.strokeRect(x + 0.5, y + 0.5, CELL_W, CELL_H);

    const data = this.history.series(key);
    let min = Infinity;
    let max = -Infinity;
    for (const v of data) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
    if (!isFinite(min)) {
      min = 0;
      max = 1;
    }
    const latest = data.length ? data[data.length - 1] : 0;

    ctx.fillStyle = "#a6adc8";
    ctx.font = "10px ui-monospace,monospace";
    ctx.fillText(label, x + 4, y + 11);
    ctx.fillStyle = color;
    ctx.textAlign = "right";
    ctx.fillText(fmt(latest), x + CELL_W - 4, y + 11);
    ctx.textAlign = "left";

    const plotY = y + HEADER;
    const plotH = CELL_H - HEADER - 4;
    const span = max - min || 1;

    if (data.length >= 2) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.25;
      for (let i = 0; i < data.length; i++) {
        const px = x + 4 + (i / (data.length - 1)) * (CELL_W - 8);
        const py = plotY + plotH - ((data[i] - min) / span) * plotH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  }
}

function fmt(v: number): string {
  const a = Math.abs(v);
  if (a >= 1000) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  if (a === 0) return "0";
  return v.toFixed(3);
}
