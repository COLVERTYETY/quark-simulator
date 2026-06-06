// Metaball cluster mode (spec §5.2). Splats additive Gaussian fields from every
// particle into an offscreen texture, then thresholds the summed field into
// blobs. Off by default; toggled via the metaballs overlay flag.

import { COMMON_WGSL } from "../gpu/shaderChunks";
import type { GpuBuffers } from "../gpu/buffers";
import { OVERLAY_FLAGS } from "../state/constants";
import type { Params } from "../state/uniforms";
import splatWgsl from "./metaballs.wgsl?raw";
import thresholdWgsl from "./metaballThreshold.wgsl?raw";

const FIELD_FORMAT: GPUTextureFormat = "rgba16float";

export class Metaballs {
  private texture!: GPUTexture;
  private view!: GPUTextureView;
  private readonly splatPipeline: GPURenderPipeline;
  private readonly thresholdPipeline: GPURenderPipeline;
  private readonly splatBindGroups: [GPUBindGroup, GPUBindGroup];
  private thresholdBindGroup!: GPUBindGroup;
  private readonly thresholdLayout: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;
  private width = 1;
  private height = 1;

  constructor(
    private readonly device: GPUDevice,
    swapFormat: GPUTextureFormat,
    buffers: GpuBuffers,
  ) {
    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
    });

    const splatLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: "read-only-storage" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: "read-only-storage" },
        },
      ],
    });
    const splatModule = device.createShaderModule({
      label: "metaball-splat",
      code: COMMON_WGSL + splatWgsl,
    });
    this.splatPipeline = device.createRenderPipeline({
      label: "metaball-splat",
      layout: device.createPipelineLayout({ bindGroupLayouts: [splatLayout] }),
      vertex: { module: splatModule, entryPoint: "vs" },
      fragment: {
        module: splatModule,
        entryPoint: "fs",
        targets: [
          {
            format: FIELD_FORMAT,
            // Additive accumulation of fields.
            blend: {
              color: { srcFactor: "one", dstFactor: "one", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
    });

    this.splatBindGroups = [
      device.createBindGroup({
        layout: splatLayout,
        entries: [
          { binding: 0, resource: { buffer: buffers.uniform } },
          { binding: 1, resource: { buffer: buffers.particles[0] } },
          { binding: 2, resource: { buffer: buffers.labels } },
        ],
      }),
      device.createBindGroup({
        layout: splatLayout,
        entries: [
          { binding: 0, resource: { buffer: buffers.uniform } },
          { binding: 1, resource: { buffer: buffers.particles[1] } },
          { binding: 2, resource: { buffer: buffers.labels } },
        ],
      }),
    ];

    this.thresholdLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });
    const thresholdModule = device.createShaderModule({
      label: "metaball-threshold",
      code: thresholdWgsl,
    });
    this.thresholdPipeline = device.createRenderPipeline({
      label: "metaball-threshold",
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.thresholdLayout],
      }),
      vertex: { module: thresholdModule, entryPoint: "vs" },
      fragment: {
        module: thresholdModule,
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

    this.resize(1, 1);
  }

  static enabled(params: Params): boolean {
    return params.hasOverlay(OVERLAY_FLAGS.metaballs);
  }

  resize(width: number, height: number): void {
    // Half-res field is plenty for soft blobs and keeps overdraw cheap.
    const w = Math.max(1, Math.floor(width / 2));
    const h = Math.max(1, Math.floor(height / 2));
    if (w === this.width && h === this.height && this.texture) return;
    this.width = w;
    this.height = h;
    this.texture?.destroy();
    this.texture = this.device.createTexture({
      label: "metaball-field",
      size: [w, h],
      format: FIELD_FORMAT,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.view = this.texture.createView();
    this.thresholdBindGroup = this.device.createBindGroup({
      layout: this.thresholdLayout,
      entries: [
        { binding: 0, resource: this.view },
        { binding: 1, resource: this.sampler },
      ],
    });
  }

  /** Splat all particles into the offscreen field texture. */
  renderField(
    encoder: GPUCommandEncoder,
    srcIndex: number,
    instanceCount: number,
  ): void {
    const pass = encoder.beginRenderPass({
      label: "metaball-field",
      colorAttachments: [
        {
          view: this.view,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.splatPipeline);
    pass.setBindGroup(0, this.splatBindGroups[srcIndex]);
    if (instanceCount > 0) pass.draw(6, instanceCount);
    pass.end();
  }

  /** Threshold + composite the field into the swapchain. */
  composite(
    encoder: GPUCommandEncoder,
    swapView: GPUTextureView,
    clear: boolean,
    clearValue: GPUColor,
  ): void {
    const pass = encoder.beginRenderPass({
      label: "metaball-composite",
      colorAttachments: [
        {
          view: swapView,
          clearValue,
          loadOp: clear ? "clear" : "load",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.thresholdPipeline);
    pass.setBindGroup(0, this.thresholdBindGroup);
    pass.draw(3);
    pass.end();
  }
}
