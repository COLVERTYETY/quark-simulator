// Records the instanced SDF render pass (spec §5.1). One draw call: 6 vertices
// per quad, instanced N times. Reads the particle buffer the compute kernel just
// wrote (via the bind group handed in), never a CPU copy.

import type { Pipelines } from "../gpu/pipelines";

export class ParticleSDF {
  constructor(private readonly pipelines: Pipelines) {}

  render(
    encoder: GPUCommandEncoder,
    view: GPUTextureView,
    renderBindGroup: GPUBindGroup,
    instanceCount: number,
    clear: boolean,
    clearValue: GPUColor,
  ): void {
    const pass = encoder.beginRenderPass({
      label: "particle-render",
      colorAttachments: [
        {
          view,
          clearValue,
          loadOp: clear ? "clear" : "load",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.pipelines.render);
    pass.setBindGroup(0, renderBindGroup);
    if (instanceCount > 0) pass.draw(6, instanceCount);
    pass.end();
  }
}
