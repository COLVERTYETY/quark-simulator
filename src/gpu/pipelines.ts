// Pipeline + bind-group creation (spec §2.2, Addendum A/B). Builds the per-frame
// compute passes (clear aux -> photon update -> matter force/integrate), the
// throttled reduction, and the two render pipelines (matter SDF dots + additive
// photon glyphs), plus the ping-pong bind groups that swap which matter buffer is
// in/out each step.

import { COMMON_WGSL } from "./shaderChunks";
import type { GpuBuffers } from "./buffers";
import forcesWgsl from "../sim/forces.wgsl?raw";
import reduceWgsl from "../sim/reduce.wgsl?raw";
import clearWgsl from "../sim/clear.wgsl?raw";
import photonsWgsl from "../sim/photons.wgsl?raw";
import histogramWgsl from "../sim/histogram.wgsl?raw";
import gridResetWgsl from "../sim/grid_reset.wgsl?raw";
import gridCountWgsl from "../sim/grid_count.wgsl?raw";
import gridScanWgsl from "../sim/grid_scan.wgsl?raw";
import gridScatterWgsl from "../sim/grid_scatter.wgsl?raw";
import treeLeafWgsl from "../sim/tree_leaf.wgsl?raw";
import treeReduceWgsl from "../sim/tree_reduce.wgsl?raw";
import particleWgsl from "../render/particle.wgsl?raw";
import photonWgsl from "../render/photon.wgsl?raw";

export interface Pipelines {
  compute: GPUComputePipeline;
  clear: GPUComputePipeline;
  photon: GPUComputePipeline;
  render: GPURenderPipeline;
  photonRender: GPURenderPipeline;
  reduce: GPUComputePipeline;
  histogram: GPUComputePipeline;
  // Acceleration-structure build passes (uniform grid + Barnes-Hut pyramid).
  gridReset: GPUComputePipeline;
  gridCount: GPUComputePipeline;
  gridScan: GPUComputePipeline;
  gridScatter: GPUComputePipeline;
  treeLeaf: GPUComputePipeline;
  treeReduce: GPUComputePipeline;
  /** computeBindGroups[i] reads particles[i], writes particles[1-i]. */
  computeBindGroups: [GPUBindGroup, GPUBindGroup];
  /** photonBindGroups[i] reads matter particles[i] for absorption. */
  photonBindGroups: [GPUBindGroup, GPUBindGroup];
  clearBindGroup: GPUBindGroup;
  gridResetBindGroup: GPUBindGroup;
  gridScanBindGroup: GPUBindGroup;
  treeReduceBindGroup: GPUBindGroup;
  /** Build passes that read matter[i] (ping-pong). */
  gridCountBindGroups: [GPUBindGroup, GPUBindGroup];
  gridScatterBindGroups: [GPUBindGroup, GPUBindGroup];
  treeLeafBindGroups: [GPUBindGroup, GPUBindGroup];
  /** renderBindGroups[i] reads particles[i]. */
  renderBindGroups: [GPUBindGroup, GPUBindGroup];
  photonRenderBindGroup: GPUBindGroup;
  /** reduceBindGroups[i] reads particles[i], writes the readout buffer. */
  reduceBindGroups: [GPUBindGroup, GPUBindGroup];
  /** histogramBindGroups[i] reads particles[i], writes the histogram buffers. */
  histogramBindGroups: [GPUBindGroup, GPUBindGroup];
}

function module(device: GPUDevice, label: string, code: string): GPUShaderModule {
  return device.createShaderModule({ label, code: COMMON_WGSL + code });
}

export function createPipelines(
  device: GPUDevice,
  format: GPUTextureFormat,
  buffers: GpuBuffers,
): Pipelines {
  const C = GPUShaderStage.COMPUTE;
  const ro = { type: "read-only-storage" } as const;
  const rw = { type: "storage" } as const;
  const un = { type: "uniform" } as const;

  // ---- Bind group layouts --------------------------------------------------
  const dyn = { type: "uniform", hasDynamicOffset: true } as const;

  const computeLayout = device.createBindGroupLayout({
    label: "compute-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: ro }, // pin
      { binding: 1, visibility: C, buffer: rw }, // pout
      { binding: 2, visibility: C, buffer: un }, // uniforms
      { binding: 3, visibility: C, buffer: rw }, // aux
      { binding: 4, visibility: C, buffer: rw }, // photons
      { binding: 5, visibility: C, buffer: rw }, // stats
      { binding: 6, visibility: C, buffer: ro }, // cellStart
      { binding: 7, visibility: C, buffer: ro }, // sortedIdx
      { binding: 8, visibility: C, buffer: ro }, // treeNodes (node.w = cell count)
    ],
  });

  const clearLayout = device.createBindGroupLayout({
    label: "clear-bgl",
    entries: [{ binding: 0, visibility: C, buffer: rw }], // aux
  });

  const photonLayout = device.createBindGroupLayout({
    label: "photon-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: rw }, // photons
      { binding: 1, visibility: C, buffer: ro }, // matter
      { binding: 2, visibility: C, buffer: rw }, // aux
      { binding: 3, visibility: C, buffer: un }, // uniforms
      { binding: 4, visibility: C, buffer: ro }, // cellStart
      { binding: 5, visibility: C, buffer: ro }, // cellCount
      { binding: 6, visibility: C, buffer: ro }, // sortedIdx
    ],
  });

  // ---- Acceleration-structure build layouts --------------------------------
  const gridResetLayout = device.createBindGroupLayout({
    label: "grid-reset-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: rw }, // cellCount
      { binding: 1, visibility: C, buffer: rw }, // cellCursor
      { binding: 2, visibility: C, buffer: un }, // uniforms
    ],
  });
  const gridCountLayout = device.createBindGroupLayout({
    label: "grid-count-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: ro }, // matter
      { binding: 1, visibility: C, buffer: rw }, // cellCount (atomic)
      { binding: 2, visibility: C, buffer: un }, // uniforms
    ],
  });
  const gridScanLayout = device.createBindGroupLayout({
    label: "grid-scan-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: ro }, // cellCount
      { binding: 1, visibility: C, buffer: rw }, // cellStart
      { binding: 2, visibility: C, buffer: un }, // uniforms
    ],
  });
  const gridScatterLayout = device.createBindGroupLayout({
    label: "grid-scatter-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: ro }, // matter
      { binding: 1, visibility: C, buffer: ro }, // cellStart
      { binding: 2, visibility: C, buffer: rw }, // cellCursor (atomic)
      { binding: 3, visibility: C, buffer: rw }, // sortedIdx
      { binding: 4, visibility: C, buffer: un }, // uniforms
    ],
  });
  const treeLeafLayout = device.createBindGroupLayout({
    label: "tree-leaf-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: ro }, // matter
      { binding: 1, visibility: C, buffer: ro }, // cellStart
      { binding: 2, visibility: C, buffer: ro }, // cellCount
      { binding: 3, visibility: C, buffer: ro }, // sortedIdx
      { binding: 4, visibility: C, buffer: rw }, // treeNodes
      { binding: 5, visibility: C, buffer: un }, // uniforms
    ],
  });
  const treeReduceLayout = device.createBindGroupLayout({
    label: "tree-reduce-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: rw }, // treeNodes
      { binding: 1, visibility: C, buffer: dyn }, // levelParams (dynamic)
      { binding: 2, visibility: C, buffer: un }, // uniforms
    ],
  });

  // Matter render also binds the classifier label buffer (for the label mode).
  const renderLayoutMatter = device.createBindGroupLayout({
    label: "render-bgl-matter",
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: un,
      },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: ro }, // particles
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: ro }, // labels
    ],
  });
  const renderLayoutPhoton = device.createBindGroupLayout({
    label: "render-bgl-photon",
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: un,
      },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: ro },
    ],
  });

  const reduceLayout = device.createBindGroupLayout({
    label: "reduce-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: ro }, // matter
      { binding: 1, visibility: C, buffer: rw }, // readout
      { binding: 2, visibility: C, buffer: un }, // uniforms
      { binding: 3, visibility: C, buffer: ro }, // stats
      { binding: 4, visibility: C, buffer: ro }, // photons
      { binding: 5, visibility: C, buffer: rw }, // aux
    ],
  });

  // ---- Pipelines -----------------------------------------------------------
  const compute = device.createComputePipeline({
    label: "force-integrate",
    layout: device.createPipelineLayout({ bindGroupLayouts: [computeLayout] }),
    compute: { module: module(device, "forces", forcesWgsl), entryPoint: "main" },
  });

  const clear = device.createComputePipeline({
    label: "clear-aux",
    layout: device.createPipelineLayout({ bindGroupLayouts: [clearLayout] }),
    compute: { module: module(device, "clear", clearWgsl), entryPoint: "main" },
  });

  const photon = device.createComputePipeline({
    label: "photon-update",
    layout: device.createPipelineLayout({ bindGroupLayouts: [photonLayout] }),
    compute: { module: module(device, "photons", photonsWgsl), entryPoint: "main" },
  });

  const reduce = device.createComputePipeline({
    label: "reduce",
    layout: device.createPipelineLayout({ bindGroupLayouts: [reduceLayout] }),
    compute: { module: module(device, "reduce", reduceWgsl), entryPoint: "main" },
  });

  const histogramLayout = device.createBindGroupLayout({
    label: "histogram-bgl",
    entries: [
      { binding: 0, visibility: C, buffer: ro }, // matter
      { binding: 1, visibility: C, buffer: rw }, // speedHist
      { binding: 2, visibility: C, buffer: rw }, // gridHist
      { binding: 3, visibility: C, buffer: un }, // uniforms
    ],
  });
  const histogram = device.createComputePipeline({
    label: "histogram",
    layout: device.createPipelineLayout({ bindGroupLayouts: [histogramLayout] }),
    compute: { module: module(device, "histogram", histogramWgsl), entryPoint: "main" },
  });

  const buildPipe = (
    label: string,
    layout: GPUBindGroupLayout,
    code: string,
  ) =>
    device.createComputePipeline({
      label,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: module(device, label, code), entryPoint: "main" },
    });

  const gridReset = buildPipe("grid-reset", gridResetLayout, gridResetWgsl);
  const gridCount = buildPipe("grid-count", gridCountLayout, gridCountWgsl);
  const gridScan = buildPipe("grid-scan", gridScanLayout, gridScanWgsl);
  const gridScatter = buildPipe("grid-scatter", gridScatterLayout, gridScatterWgsl);
  const treeLeaf = buildPipe("tree-leaf", treeLeafLayout, treeLeafWgsl);
  const treeReduce = buildPipe("tree-reduce", treeReduceLayout, treeReduceWgsl);

  const premultiplied: GPUBlendState = {
    color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  };
  const additive: GPUBlendState = {
    color: { srcFactor: "one", dstFactor: "one", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
  };

  const particleModule = module(device, "particle", particleWgsl);
  const render = device.createRenderPipeline({
    label: "particle-sdf",
    layout: device.createPipelineLayout({ bindGroupLayouts: [renderLayoutMatter] }),
    vertex: { module: particleModule, entryPoint: "vs" },
    fragment: {
      module: particleModule,
      entryPoint: "fs",
      targets: [{ format, blend: premultiplied }],
    },
    primitive: { topology: "triangle-list" },
  });

  const photonModule = module(device, "photon", photonWgsl);
  const photonRender = device.createRenderPipeline({
    label: "photon-glyph",
    layout: device.createPipelineLayout({ bindGroupLayouts: [renderLayoutPhoton] }),
    vertex: { module: photonModule, entryPoint: "vs" },
    fragment: {
      module: photonModule,
      entryPoint: "fs",
      targets: [{ format, blend: additive }],
    },
    primitive: { topology: "triangle-list" },
  });

  // ---- Bind groups ---------------------------------------------------------
  const [a, b] = buffers.particles;
  const u = buffers.uniform;

  const makeCompute = (pin: GPUBuffer, pout: GPUBuffer, label: string) =>
    device.createBindGroup({
      label,
      layout: computeLayout,
      entries: [
        { binding: 0, resource: { buffer: pin } },
        { binding: 1, resource: { buffer: pout } },
        { binding: 2, resource: { buffer: u } },
        { binding: 3, resource: { buffer: buffers.aux } },
        { binding: 4, resource: { buffer: buffers.photons } },
        { binding: 5, resource: { buffer: buffers.perParticleStats } },
        { binding: 6, resource: { buffer: buffers.cellStart } },
        { binding: 7, resource: { buffer: buffers.sortedIdx } },
        { binding: 8, resource: { buffer: buffers.treeNodes } },
      ],
    });
  const computeBindGroups: [GPUBindGroup, GPUBindGroup] = [
    makeCompute(a, b, "compute-A->B"),
    makeCompute(b, a, "compute-B->A"),
  ];

  const makePhoton = (matter: GPUBuffer, label: string) =>
    device.createBindGroup({
      label,
      layout: photonLayout,
      entries: [
        { binding: 0, resource: { buffer: buffers.photons } },
        { binding: 1, resource: { buffer: matter } },
        { binding: 2, resource: { buffer: buffers.aux } },
        { binding: 3, resource: { buffer: u } },
        { binding: 4, resource: { buffer: buffers.cellStart } },
        { binding: 5, resource: { buffer: buffers.cellCount } },
        { binding: 6, resource: { buffer: buffers.sortedIdx } },
      ],
    });
  const photonBindGroups: [GPUBindGroup, GPUBindGroup] = [
    makePhoton(a, "photon-readA"),
    makePhoton(b, "photon-readB"),
  ];

  const clearBindGroup = device.createBindGroup({
    label: "clear-aux",
    layout: clearLayout,
    entries: [{ binding: 0, resource: { buffer: buffers.aux } }],
  });

  // ---- Acceleration-structure build bind groups ----------------------------
  const gridResetBindGroup = device.createBindGroup({
    label: "grid-reset",
    layout: gridResetLayout,
    entries: [
      { binding: 0, resource: { buffer: buffers.cellCount } },
      { binding: 1, resource: { buffer: buffers.cellCursor } },
      { binding: 2, resource: { buffer: u } },
    ],
  });
  const gridScanBindGroup = device.createBindGroup({
    label: "grid-scan",
    layout: gridScanLayout,
    entries: [
      { binding: 0, resource: { buffer: buffers.cellCount } },
      { binding: 1, resource: { buffer: buffers.cellStart } },
      { binding: 2, resource: { buffer: u } },
    ],
  });
  const treeReduceBindGroup = device.createBindGroup({
    label: "tree-reduce",
    layout: treeReduceLayout,
    entries: [
      { binding: 0, resource: { buffer: buffers.treeNodes } },
      {
        binding: 1,
        resource: { buffer: buffers.levelParams, offset: 0, size: 16 },
      },
      { binding: 2, resource: { buffer: u } },
    ],
  });
  const makeGridCount = (matter: GPUBuffer, label: string) =>
    device.createBindGroup({
      label,
      layout: gridCountLayout,
      entries: [
        { binding: 0, resource: { buffer: matter } },
        { binding: 1, resource: { buffer: buffers.cellCount } },
        { binding: 2, resource: { buffer: u } },
      ],
    });
  const gridCountBindGroups: [GPUBindGroup, GPUBindGroup] = [
    makeGridCount(a, "grid-count-A"),
    makeGridCount(b, "grid-count-B"),
  ];
  const makeGridScatter = (matter: GPUBuffer, label: string) =>
    device.createBindGroup({
      label,
      layout: gridScatterLayout,
      entries: [
        { binding: 0, resource: { buffer: matter } },
        { binding: 1, resource: { buffer: buffers.cellStart } },
        { binding: 2, resource: { buffer: buffers.cellCursor } },
        { binding: 3, resource: { buffer: buffers.sortedIdx } },
        { binding: 4, resource: { buffer: u } },
      ],
    });
  const gridScatterBindGroups: [GPUBindGroup, GPUBindGroup] = [
    makeGridScatter(a, "grid-scatter-A"),
    makeGridScatter(b, "grid-scatter-B"),
  ];
  const makeTreeLeaf = (matter: GPUBuffer, label: string) =>
    device.createBindGroup({
      label,
      layout: treeLeafLayout,
      entries: [
        { binding: 0, resource: { buffer: matter } },
        { binding: 1, resource: { buffer: buffers.cellStart } },
        { binding: 2, resource: { buffer: buffers.cellCount } },
        { binding: 3, resource: { buffer: buffers.sortedIdx } },
        { binding: 4, resource: { buffer: buffers.treeNodes } },
        { binding: 5, resource: { buffer: u } },
      ],
    });
  const treeLeafBindGroups: [GPUBindGroup, GPUBindGroup] = [
    makeTreeLeaf(a, "tree-leaf-A"),
    makeTreeLeaf(b, "tree-leaf-B"),
  ];

  const renderBindGroups: [GPUBindGroup, GPUBindGroup] = [
    device.createBindGroup({
      label: "render-A",
      layout: renderLayoutMatter,
      entries: [
        { binding: 0, resource: { buffer: u } },
        { binding: 1, resource: { buffer: a } },
        { binding: 2, resource: { buffer: buffers.labels } },
      ],
    }),
    device.createBindGroup({
      label: "render-B",
      layout: renderLayoutMatter,
      entries: [
        { binding: 0, resource: { buffer: u } },
        { binding: 1, resource: { buffer: b } },
        { binding: 2, resource: { buffer: buffers.labels } },
      ],
    }),
  ];

  const photonRenderBindGroup = device.createBindGroup({
    label: "photon-render",
    layout: renderLayoutPhoton,
    entries: [
      { binding: 0, resource: { buffer: u } },
      { binding: 1, resource: { buffer: buffers.photons } },
    ],
  });

  const makeReduce = (matter: GPUBuffer, label: string) =>
    device.createBindGroup({
      label,
      layout: reduceLayout,
      entries: [
        { binding: 0, resource: { buffer: matter } },
        { binding: 1, resource: { buffer: buffers.readout } },
        { binding: 2, resource: { buffer: u } },
        { binding: 3, resource: { buffer: buffers.perParticleStats } },
        { binding: 4, resource: { buffer: buffers.photons } },
        { binding: 5, resource: { buffer: buffers.aux } },
      ],
    });
  const reduceBindGroups: [GPUBindGroup, GPUBindGroup] = [
    makeReduce(a, "reduce-A"),
    makeReduce(b, "reduce-B"),
  ];

  const makeHist = (matter: GPUBuffer, label: string) =>
    device.createBindGroup({
      label,
      layout: histogramLayout,
      entries: [
        { binding: 0, resource: { buffer: matter } },
        { binding: 1, resource: { buffer: buffers.speedHist } },
        { binding: 2, resource: { buffer: buffers.gridHist } },
        { binding: 3, resource: { buffer: u } },
      ],
    });
  const histogramBindGroups: [GPUBindGroup, GPUBindGroup] = [
    makeHist(a, "hist-A"),
    makeHist(b, "hist-B"),
  ];

  return {
    compute,
    clear,
    photon,
    render,
    photonRender,
    reduce,
    histogram,
    gridReset,
    gridCount,
    gridScan,
    gridScatter,
    treeLeaf,
    treeReduce,
    computeBindGroups,
    photonBindGroups,
    clearBindGroup,
    gridResetBindGroup,
    gridScanBindGroup,
    treeReduceBindGroup,
    gridCountBindGroups,
    gridScatterBindGroups,
    treeLeafBindGroups,
    renderBindGroups,
    photonRenderBindGroup,
    reduceBindGroups,
    histogramBindGroups,
  };
}
