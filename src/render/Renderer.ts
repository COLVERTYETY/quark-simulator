// Frame composition (spec §5, §6): clears, optional field overlays behind the
// particles, the instanced SDF particle draw, and the optional metaball cluster
// pass on top. Whichever pass runs first owns the clear so the swapchain is
// always initialized even when every layer is toggled off.

import type { GpuContext } from "../gpu/device";
import type { GpuBuffers } from "../gpu/buffers";
import type { Pipelines } from "../gpu/pipelines";
import type { Params } from "../state/uniforms";
import { MAX_PHOTONS, OVERLAY_FLAGS } from "../state/constants";
import { ParticleSDF } from "./ParticleSDF";
import { FieldOverlay } from "./overlays/FieldOverlay";
import { Metaballs } from "./Metaballs";

const CLEAR: GPUColor = { r: 0.02, g: 0.027, b: 0.051, a: 1 };

export class Renderer {
  private readonly particles: ParticleSDF;
  private readonly fields: FieldOverlay;
  private readonly metaballs: Metaballs;

  constructor(
    private readonly gpu: GpuContext,
    device: GPUDevice,
    private readonly pipelines: Pipelines,
    buffers: GpuBuffers,
    private readonly params: Params,
  ) {
    this.particles = new ParticleSDF(pipelines);
    this.fields = new FieldOverlay(device, gpu.format, buffers);
    this.metaballs = new Metaballs(device, gpu.format, buffers);
  }

  resize(width: number, height: number): void {
    this.metaballs.resize(width, height);
  }

  render(
    encoder: GPUCommandEncoder,
    srcIndex: number,
    instanceCount: number,
  ): void {
    const view = this.gpu.context.getCurrentTexture().createView();
    let cleared = false;

    if (FieldOverlay.enabled(this.params)) {
      this.fields.renderOffscreen(encoder, srcIndex);
      this.fields.composite(encoder, view, !cleared, CLEAR);
      cleared = true;
    }

    // Metaball cluster mode replaces the plain particle dots so the two layers
    // don't fight; the field overlays (if any) still render behind it.
    const metaOn = Metaballs.enabled(this.params);

    if (this.params.hasOverlay(OVERLAY_FLAGS.particles) && !metaOn) {
      this.particles.render(
        encoder,
        view,
        this.pipelines.renderBindGroups[srcIndex],
        instanceCount,
        !cleared,
        CLEAR,
      );
      cleared = true;
    }

    if (metaOn) {
      this.metaballs.renderField(encoder, srcIndex, instanceCount);
      this.metaballs.composite(encoder, view, !cleared, CLEAR);
      cleared = true;
    }

    // Photon glyphs (additive) draw on top of whatever matter layer is active.
    if (this.params.hasOverlay(OVERLAY_FLAGS.photons)) {
      const pass = encoder.beginRenderPass({
        label: "photon-glyphs",
        colorAttachments: [
          {
            view,
            clearValue: CLEAR,
            loadOp: cleared ? "load" : "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(this.pipelines.photonRender);
      pass.setBindGroup(0, this.pipelines.photonRenderBindGroup);
      pass.draw(6, MAX_PHOTONS);
      pass.end();
      cleared = true;
    }

    if (!cleared) {
      // Nothing visible toggled on; still clear so the canvas isn't stale.
      const pass = encoder.beginRenderPass({
        label: "clear-only",
        colorAttachments: [
          { view, clearValue: CLEAR, loadOp: "clear", storeOp: "store" },
        ],
      });
      pass.end();
    }
  }
}
