// Bootstrap, capability check, and frame loop (spec §2.2, §8, §9).
//
// Frame loop: update uniforms -> (optional) compute dispatch -> ping-pong swap is
// encapsulated in Simulation -> render the freshly written buffer -> submit.
// Pausing skips only the compute dispatch; the render still runs.

import { initWebGPU, showCapabilityNotice } from "./gpu/device";
import { createBuffers } from "./gpu/buffers";
import { createPipelines } from "./gpu/pipelines";
import { Simulation } from "./sim/Simulation";
import { PhotonInjector } from "./sim/PhotonInjector";
import { seedSoup, type InitParams } from "./sim/init";
import { Renderer } from "./render/Renderer";
import { Camera } from "./ui/Camera";
import { AddParticleTool } from "./ui/AddParticleTool";
import { Controls, type SimController } from "./ui/Controls";
import { PhotonRainPanel } from "./ui/PhotonRainPanel";
import { BoundaryPanel } from "./ui/BoundaryPanel";
import { StatsPanel } from "./ui/StatsPanel";
import { StatsHistory } from "./ui/StatsHistory";
import { Legend } from "./ui/Legend";
import { LabelsOverlay } from "./ui/LabelsOverlay";
import { OverviewDialog } from "./ui/OverviewDialog";
import { BenchmarkPanel } from "./ui/BenchmarkPanel";
import { info } from "./ui/infoTips";
import { Classifier } from "./sim/Classifier";
import type { Probe, Scenario } from "./sim/scenarios";
import { applyParamSet } from "./sim/tuning";
import { Params } from "./state/uniforms";
import { buildPreset } from "./state/presets";
import { DEFAULT_INIT, MASSES, OVERLAY_FLAGS, STATS } from "./state/constants";

async function main(): Promise<void> {
  const canvas = document.getElementById("gpu") as HTMLCanvasElement;
  const readoutsEl = document.getElementById("readouts") as HTMLDivElement;

  let gpu;
  try {
    gpu = await initWebGPU(canvas);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    showCapabilityNotice(detail);
    return;
  }

  const { device } = gpu;
  const params = new Params();
  const buffers = createBuffers(device);
  const pipelines = createPipelines(device, gpu.format, buffers);

  const sim = new Simulation(device, buffers, pipelines, params);
  const renderer = new Renderer(gpu, device, pipelines, buffers, params);
  const camera = new Camera(canvas, params);

  const initParams: InitParams = { ...DEFAULT_INIT };

  // Resize handling (sets aspect + box width). Run before the first seed so the
  // soup is spread across the full, aspect-matched box.
  const classifier = new Classifier();
  const labelsOverlay = new LabelsOverlay(camera);
  let classifierCounts: Record<string, number> = {};

  const onResize = () => {
    const { width, height } = gpu.resize();
    camera.updateAspect(width, height);
    renderer.resize(width, height);
    labelsOverlay.resize();
  };
  window.addEventListener("resize", onResize);
  onResize();

  const injector = new PhotonInjector(device, buffers.photons, params);
  const statsPanel = new StatsPanel(new StatsHistory(STATS.historyLen));

  // Benchmark / scenario state. When a scenario is loaded we evaluate it live
  // against a start probe captured on the first classify tick after load.
  let activeScenario: Scenario | null = null;
  let activeStart: Probe | null = null;
  let scenarioLoadMs = 0;
  let benchmarkPanel: BenchmarkPanel | undefined;

  const reseed = () => {
    sim.seed(seedSoup(initParams, params.boxHalfX, params.boxHalfY));
    // Seed one hydrogen atom at the center so the default scene always contains
    // a recognizable bound structure (its floating "H" tag shows immediately).
    for (const p of buildPreset("hydrogen", [0, 0], [0, 0], {
      kE: params.kE,
      eps: params.eps,
    })) {
      sim.addParticle(p);
    }
    injector.reset();
    statsPanel.clear();
    classifier.reset();
    labelsOverlay.clear();
    classifierCounts = {};
    activeScenario = null;
    activeStart = null;
    benchmarkPanel?.clearVerdict();
  };
  reseed();

  const addTool = new AddParticleTool(canvas, camera, sim, params);

  // Controller bridges UI actions into the loop.
  let stepRequested = false;
  const controller: SimController = {
    paused: false,
    requestStep: () => {
      stepRequested = true;
    },
    reseed,
    fitView: () => camera.fitToBox(),
    setWorldHeight: (height: number) => {
      camera.setWorldHalfHeight(height / 2);
      labelsOverlay.resize();
    },
  };
  const controls = new Controls(params, initParams, controller, addTool);
  const rainPanel = new PhotonRainPanel(injector, controls.gui);
  new BoundaryPanel(params, controls.gui);

  // Classifier tuning (CPU-only thresholds; see Classifier.ts).
  const clf = controls.gui.addFolder("Identity / classifier");
  info(clf.add(classifier.config, "bondQuark", 1.0, 5.0, 0.1).name("quark bond r"), "bondQuark");
  info(clf.add(classifier.config, "atomRadius", 4.0, 24.0, 0.5).name("atom radius"), "atomRadius");
  info(clf.add(classifier.config, "colorEps", 0.1, 1.0, 0.05).name("colorless eps"), "colorEps");
  info(clf.add(classifier.config, "stableTime", 0.2, 3.0, 0.05).name("stable time (s)"), "stableTime");
  clf.close();

  new OverviewDialog();

  const loadScenario = (s: Scenario) => {
    params.yukawaOn = s.yukawa ?? false;
    if (s.matterBoundary) params.matterBoundary = s.matterBoundary;
    if (s.photonBoundary) params.photonBoundary = s.photonBoundary;
    for (const src of injector.sources) src.enabled = false;
    injector.reset();
    const env = {
      cSim: params.cSim,
      halfX: params.boxHalfX,
      halfY: params.boxHalfY,
      kE: params.kE,
      eps: params.eps,
      mElectron: MASSES.electron,
    };
    sim.seedState(s.setup(env));
    classifier.reset();
    labelsOverlay.clear();
    classifierCounts = {};
    statsPanel.clear();
    camera.fitToBox();
    activeScenario = s;
    activeStart = null;
    scenarioLoadMs = performance.now();
  };

  benchmarkPanel = new BenchmarkPanel(params, controls.gui, {
    loadScenario,
    loadTuned: (data) => {
      // Apply the headless optimizer's output onto the live sim + classifier.
      // Mutate in place so the lil-gui controllers keep their bindings.
      applyParamSet(params, data.params);
      Object.assign(classifier.config, data.classifier);
      controls.gui.controllersRecursive().forEach((c) => c.updateDisplay());
    },
  });

  const legend = new Legend();
  legend.update(params.colorMode);

  // Throttled readout; cadence follows the stats panel sample-rate (4-10 Hz).
  let lastReadoutTime = 0;
  let fps = 0;
  let lastFrame = performance.now();

  // Classifier runs on its own slow cadence (full ~196 KB readback is costly).
  const CLASSIFY_INTERVAL_MS = 250; // ~4 Hz
  let lastClassifyTime = 0;
  let lastClassifySample = 0;

  const frame = (now: number) => {
    const dtMs = now - lastFrame;
    lastFrame = now;
    fps = fps * 0.9 + (1000 / Math.max(1, dtMs)) * 0.1;

    params.time = now * 0.001;
    legend.update(params.colorMode);
    legend.reflow();
    rainPanel.refresh();
    sim.writeUniforms();

    const encoder = device.createCommandEncoder({ label: "frame" });

    const advance = !controller.paused || stepRequested;
    if (advance) {
      injector.update(stepRequested ? params.baseDt : dtMs * 0.001);
      sim.step(encoder);
    }
    stepRequested = false;

    renderer.render(encoder, sim.srcIndex, sim.n);

    const doReadout =
      now - lastReadoutTime > statsPanel.sampleIntervalMs && !sim.readbackBusy;
    if (doReadout) {
      sim.encodeReduction(encoder);
      lastReadoutTime = now;
    }

    // Classifier readback (separate, slow cadence; skip while one is in flight).
    const doClassify =
      now - lastClassifyTime > CLASSIFY_INTERVAL_MS && !sim.classifierBusy;
    if (doClassify) {
      sim.encodeParticleReadback(encoder);
    }

    device.queue.submit([encoder.finish()]);

    if (doReadout) {
      void sim.pollReadout().then(() => {
        updateReadouts(fps);
        if (advance) {
          statsPanel.push(
            sim.lastReadout,
            now,
            sim.lastEntropy.sV,
            sim.lastEntropy.sX,
          );
        }
      });
    }

    if (doClassify) {
      const dtSample = (now - lastClassifySample) / 1000;
      lastClassifyTime = now;
      lastClassifySample = now;
      void sim.pollParticles().then((data) => {
        if (!data) return;
        const result = classifier.classify(data, sim.n, dtSample);
        sim.writeLabels(result.labels);
        classifierCounts = result.counts;
        labelsOverlay.setClusters(result.clusters);

        // Live scenario verdict against the start probe.
        if (activeScenario && benchmarkPanel) {
          const elapsed = (now - scenarioLoadMs) / 1000;
          const probe: Probe = {
            readout: { ...sim.lastReadout },
            counts: result.counts,
            clusters: result.clusters,
            particles: data,
            n: sim.n,
            elapsed,
          };
          if (!activeStart) activeStart = probe;
          const ev = activeScenario.evaluate(probe, activeStart);
          benchmarkPanel.setVerdict(activeScenario.name, ev, elapsed);
        }
      });
    }

    // Floating identity tags follow the labels overlay flag.
    const showLabels = params.hasOverlay(OVERLAY_FLAGS.labels);
    labelsOverlay.setVisible(showLabels);
    if (showLabels) labelsOverlay.draw();

    requestAnimationFrame(frame);
  };

  const updateReadouts = (currentFps: number) => {
    const r = sim.lastReadout;
    const p = Math.hypot(r.momentumX, r.momentumY);
    const c = classifierCounts;
    const pop =
      `p+ ${c.proton ?? 0}  n ${c.neutron ?? 0}  H ${c.atom ?? 0}\n` +
      `\u03c0 ${c.meson ?? 0}  Nuc ${c.nucleus ?? 0}  q ${c.freeQuark ?? 0}`;
    readoutsEl.textContent =
      `N        ${sim.n}\n` +
      `FPS      ${currentFps.toFixed(0)}\n` +
      `KE (T)   ${r.ke.toFixed(2)}\n` +
      `PE       ${r.pe.toFixed(2)}\n` +
      `|p|      ${p.toFixed(3)}\n` +
      `photons  ${r.photonCount.toFixed(0)}\n` +
      `radiated ${r.radiated.toFixed(1)}\n` +
      `leaked   ${r.leaked.toFixed(1)}\n` +
      `S_v/S_x  ${sim.lastEntropy.sV.toFixed(2)}/${sim.lastEntropy.sX.toFixed(2)}\n` +
      `${pop}\n` +
      `${controller.paused ? "PAUSED" : "running"}`;
  };

  // Initial paint of readouts.
  updateReadouts(0);
  requestAnimationFrame(frame);
}

void main();
