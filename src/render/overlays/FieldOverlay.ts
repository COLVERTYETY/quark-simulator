// Field overlay passes (spec §6): color-field / charge-field / velocity, rendered
// at low resolution into an offscreen texture, then composited under the
// particles. Reads the same particle buffer the sim wrote (read-only).

import { COMMON_WGSL } from "../../gpu/shaderChunks";
import type { GpuBuffers } from "../../gpu/buffers";
import { OVERLAY_FLAGS } from "../../state/constants";
import type { Params } from "../../state/uniforms";
import fieldsWgsl from "./fields.wgsl?raw";
import compositeWgsl from "./composite.wgsl?raw";

const FIELD_RES = 384;
const FIELD_FORMAT: GPUTextureFormat = "rgba16float";

const FIELD_MASK =
  OVERLAY_FLAGS.colorField | OVERLAY_FLAGS.chargeField | OVERLAY_FLAGS.velocity;

export class FieldOverlay {
  private readonly texture: GPUTexture;
  private readonly view: GPUTextureView;
  private readonly fieldsPipeline: GPURenderPipeline;
  private readonly compositePipeline: GPURenderPipeline;
  private readonly fieldsBindGroups: [GPUBindGroup, GPUBindGroup];
  private readonly compositeBindGroup: GPUBindGroup;

  constructor(
    device: GPUDevice,
    swapFormat: GPUTextureFormat,
    buffers: GpuBuffers,
  ) {
    this.texture = device.createTexture({
      label: "field-overlay",
      size: [FIELD_RES, FIELD_RES],
      format: FIELD_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.view = this.texture.createView();

    const sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
    });

    const fieldsLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: "read-only-storage" },
        },
      ],
    });

    const fieldsModule = device.createShaderModule({
      label: "fields",
      code: COMMON_WGSL + fieldsWgsl,
    });
    this.fieldsPipeline = device.createRenderPipeline({
      label: "fields",
      layout: device.createPipelineLayout({ bindGroupLayouts: [fieldsLayout] }),
      vertex: { module: fieldsModule, entryPoint: "vs" },
      fragment: {
        module: fieldsModule,
        entryPoint: "fs",
        targets: [{ format: FIELD_FORMAT }],
      },
      primitive: { topology: "triangle-list" },
    });

    this.fieldsBindGroups = [
      device.createBindGroup({
        layout: fieldsLayout,
        entries: [
          { binding: 0, resource: { buffer: buffers.uniform } },
          { binding: 1, resource: { buffer: buffers.particles[0] } },
        ],
      }),
      device.createBindGroup({
        layout: fieldsLayout,
        entries: [
          { binding: 0, resource: { buffer: buffers.uniform } },
          { binding: 1, resource: { buffer: buffers.particles[1] } },
        ],
      }),
    ];

    const compositeLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });
    const compositeModule = device.createShaderModule({
      label: "composite",
      code: compositeWgsl,
    });
    this.compositePipeline = device.createRenderPipeline({
      label: "field-composite",
      layout: device.createPipelineLayout({
        bindGroupLayouts: [compositeLayout],
      }),
      vertex: { module: compositeModule, entryPoint: "vs" },
      fragment: {
        module: compositeModule,
        entryPoint: "fs",
        targets: [
          {
            format: swapFormat,
            blend: {
              color: {
                srcFactor: "one",
                dstFactor: "one-minus-src-alpha",
                operation: "add",
              },
              alpha: {
                srcFactor: "one",
                dstFactor: "one-minus-src-alpha",
                operation: "add",
              },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
    });

    this.compositeBindGroup = device.createBindGroup({
      layout: compositeLayout,
      entries: [
        { binding: 0, resource: this.view },
        { binding: 1, resource: sampler },
      ],
    });
  }

  static enabled(params: Params): boolean {
    return (params.flags & FIELD_MASK) !== 0;
  }

  /** Render the enabled fields into the offscreen texture. */
  renderOffscreen(encoder: GPUCommandEncoder, srcIndex: number): void {
    const pass = encoder.beginRenderPass({
      label: "fields-offscreen",
      colorAttachments: [
        {
          view: this.view,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.fieldsPipeline);
    pass.setBindGroup(0, this.fieldsBindGroups[srcIndex]);
    pass.draw(3);
    pass.end();
  }

  /** Composite the offscreen texture into the swapchain view. */
  composite(
    encoder: GPUCommandEncoder,
    swapView: GPUTextureView,
    clear: boolean,
    clearValue: GPUColor,
  ): void {
    const pass = encoder.beginRenderPass({
      label: "fields-composite",
      colorAttachments: [
        {
          view: swapView,
          clearValue,
          loadOp: clear ? "clear" : "load",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.compositePipeline);
    pass.setBindGroup(0, this.compositeBindGroup);
    pass.draw(3);
    pass.end();
  }
}
