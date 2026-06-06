// 2D orthographic camera (spec §7). Writes camPan/camZoom/aspect into Params;
// no engine camera. Mouse wheel = zoom toward cursor, drag = pan.

import type { Params } from "../state/uniforms";

export class Camera {
  /** When false, left-drag panning is suppressed (e.g. while add-particle is active). */
  panEnabled = true;

  private dragging = false;
  private lastX = 0;
  private lastY = 0;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly params: Params,
  ) {
    this.fitToBox();
    canvas.addEventListener("wheel", this.onWheel, { passive: false });
    canvas.addEventListener("pointerdown", this.onPointerDown);
    window.addEventListener("pointermove", this.onPointerMove);
    window.addEventListener("pointerup", this.onPointerUp);
  }

  /** Frame the whole sim box (which tracks the viewport aspect) edge to edge. */
  fitToBox(): void {
    this.params.camPan = [0, 0];
    // boxHalfY maps to ~0.98 of clip's 1.0; boxHalfX (= boxHalfY * aspect) then
    // fills the width because worldToClip divides x by aspect. Derived from the
    // live box height so it tracks the world-size control.
    this.params.camZoom = 0.98 / this.params.boxHalfY;
  }

  /** Resize the world box (height in world units) and reframe it. */
  setWorldHalfHeight(halfY: number): void {
    this.params.boxHalfY = halfY;
    this.params.boxHalfX = halfY * this.params.aspect;
    this.fitToBox();
  }

  updateAspect(width: number, height: number): void {
    const aspect = width / Math.max(1, height);
    this.params.aspect = aspect;
    // Stretch the box horizontally to match the viewport so it fills the canvas.
    this.params.boxHalfX = this.params.boxHalfY * aspect;
  }

  /** Canvas client pixel -> world coordinates (inverse of worldToClip). */
  screenToWorld(clientX: number, clientY: number): [number, number] {
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -(((clientY - rect.top) / rect.height) * 2 - 1);
    const { camZoom, aspect, camPan } = this.params;
    return [
      (ndcX * aspect) / camZoom + camPan[0],
      ndcY / camZoom + camPan[1],
    ];
  }

  /** World coordinates -> canvas client pixel (inverse of screenToWorld). */
  worldToScreen(wx: number, wy: number): [number, number] {
    const rect = this.canvas.getBoundingClientRect();
    const { camZoom, aspect, camPan } = this.params;
    const ndcX = ((wx - camPan[0]) * camZoom) / aspect;
    const ndcY = (wy - camPan[1]) * camZoom;
    return [
      ((ndcX + 1) / 2) * rect.width,
      ((1 - ndcY) / 2) * rect.height,
    ];
  }

  private onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    const before = this.screenToWorld(e.clientX, e.clientY);
    const factor = Math.exp(-e.deltaY * 0.0015);
    this.params.camZoom = Math.min(2, Math.max(0.001, this.params.camZoom * factor));
    // Keep the world point under the cursor fixed.
    const after = this.screenToWorld(e.clientX, e.clientY);
    this.params.camPan[0] += before[0] - after[0];
    this.params.camPan[1] += before[1] - after[1];
  };

  private onPointerDown = (e: PointerEvent): void => {
    if (!this.panEnabled || e.button !== 0) return;
    this.dragging = true;
    this.lastX = e.clientX;
    this.lastY = e.clientY;
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (!this.dragging) return;
    const prev = this.screenToWorld(this.lastX, this.lastY);
    const cur = this.screenToWorld(e.clientX, e.clientY);
    this.params.camPan[0] -= cur[0] - prev[0];
    this.params.camPan[1] -= cur[1] - prev[1];
    this.lastX = e.clientX;
    this.lastY = e.clientY;
  };

  private onPointerUp = (): void => {
    this.dragging = false;
  };
}
