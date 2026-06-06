// WebGPU device bring-up (spec §2.2, §9 phase 1): adapter -> device -> context.
// No WebGL2 fallback by design; on absence we surface a capability notice.

export interface GpuContext {
  device: GPUDevice;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  canvas: HTMLCanvasElement;
  /** Resize the canvas backing store to match its CSS size * devicePixelRatio. */
  resize(): { width: number; height: number };
}

export class WebGPUUnavailableError extends Error {
  constructor(detail: string) {
    super(detail);
    this.name = "WebGPUUnavailableError";
  }
}

export async function initWebGPU(
  canvas: HTMLCanvasElement,
): Promise<GpuContext> {
  if (!("gpu" in navigator) || !navigator.gpu) {
    throw new WebGPUUnavailableError(
      "navigator.gpu is undefined — this browser does not expose the WebGPU API.",
    );
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) {
    throw new WebGPUUnavailableError(
      "requestAdapter() returned null — no compatible GPU adapter was found.",
    );
  }

  const device = await adapter.requestDevice();
  device.lost.then((info) => {
    // Surfaces driver resets / context loss in the console for debugging.
    console.error("WebGPU device lost:", info.reason, info.message);
  });
  // Surface validation / out-of-memory errors that would otherwise be swallowed
  // by the empty catch in the throttled readback path (Simulation.pollReadout).
  device.addEventListener("uncapturederror", (event) => {
    const e = event as GPUUncapturedErrorEvent;
    console.error("WebGPU uncaptured error:", e.error.message);
  });

  const context = canvas.getContext("webgpu");
  if (!context) {
    throw new WebGPUUnavailableError(
      "canvas.getContext('webgpu') returned null.",
    );
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device,
    format,
    alphaMode: "premultiplied",
  });

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    return { width, height };
  };
  resize();

  return { device, context, format, canvas, resize };
}

/** Show the in-DOM capability notice and stop. */
export function showCapabilityNotice(detail: string): void {
  const notice = document.getElementById("notice");
  const detailEl = document.getElementById("notice-detail");
  if (detailEl) detailEl.textContent = detail;
  notice?.classList.add("show");
}
