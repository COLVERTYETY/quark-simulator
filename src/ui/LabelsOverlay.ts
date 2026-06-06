// Floating identity tags drawn over the GPU canvas (spec §6 labels overlay).
// A transparent 2D canvas pinned over #gpu; redrawn each frame from the latest
// classifier result so tags track clusters as the camera pans/zooms. Purely
// presentational -- no simulation state is touched.

import type { Camera } from "./Camera";
import type { ClusterLabel } from "../sim/Classifier";

// Clusters are reclassified only a few times per second; between updates we
// dead-reckon each tag from its cluster's mean velocity so it glides with the
// particles instead of stuttering. Capped so a stalled classify can't fling tags.
const MAX_EXTRAPOLATION_SEC = 0.4;

export class LabelsOverlay {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private clusters: ClusterLabel[] = [];
  private updatedAt = 0; // seconds (performance.now/1000) of last setClusters

  constructor(private readonly camera: Camera) {
    this.canvas = document.createElement("canvas");
    const s = this.canvas.style;
    s.position = "fixed";
    s.inset = "0";
    s.width = "100%";
    s.height = "100%";
    s.pointerEvents = "none";
    // Insert above #gpu but below the readouts/legend overlay (DOM order).
    const app = document.getElementById("app") ?? document.body;
    const overlay = document.getElementById("overlay");
    if (overlay) app.insertBefore(this.canvas, overlay);
    else app.appendChild(this.canvas);
    this.ctx = this.canvas.getContext("2d") as CanvasRenderingContext2D;
    this.resize();
  }

  resize(): void {
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.floor(window.innerWidth * dpr);
    this.canvas.height = Math.floor(window.innerHeight * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  setClusters(clusters: ClusterLabel[]): void {
    this.clusters = clusters;
    this.updatedAt = performance.now() / 1000;
  }

  clear(): void {
    this.clusters = [];
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  setVisible(v: boolean): void {
    this.canvas.style.display = v ? "block" : "none";
  }

  /** Redraw all tags at current camera transform. */
  draw(): void {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.font = "600 12px ui-monospace, Menlo, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const age = Math.min(
      Math.max(performance.now() / 1000 - this.updatedAt, 0),
      MAX_EXTRAPOLATION_SEC,
    );
    for (const c of this.clusters) {
      // Skip noise: only tag bound/identified structures, not lone unknowns.
      if (c.typeId === 0) continue;
      // Dead-reckon the world position so the tag tracks its moving cluster.
      const [sx, sy] = this.camera.worldToScreen(c.cx + c.vx * age, c.cy + c.vy * age);
      const alpha = c.stable ? 1 : 0.5;
      ctx.lineWidth = 3;
      ctx.strokeStyle = `rgba(5, 7, 13, ${0.85 * alpha})`;
      ctx.strokeText(c.tag, sx, sy);
      ctx.fillStyle = c.stable
        ? `rgba(230, 235, 250, ${alpha})`
        : `rgba(180, 188, 210, ${alpha})`;
      ctx.fillText(c.tag, sx, sy);
    }
  }
}
