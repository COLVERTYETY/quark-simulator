// Dev helper: reconstruct the exact WGSL modules the app compiles (COMMON_WGSL
// prefix + each shader) and write them to .wgsl-check/ so naga can validate them.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(root, ".wgsl-check");
mkdirSync(outDir, { recursive: true });

const chunks = readFileSync(join(root, "src/gpu/shaderChunks.ts"), "utf8");
const m = chunks.match(/COMMON_WGSL = \/\* wgsl \*\/ `([\s\S]*?)`;/);
if (!m) throw new Error("Could not extract COMMON_WGSL");
const COMMON = m[1];

// [output name, shader path, prepend common?]
const targets = [
  ["forces", "src/sim/forces.wgsl", true],
  ["reduce", "src/sim/reduce.wgsl", true],
  ["clear", "src/sim/clear.wgsl", true],
  ["photons", "src/sim/photons.wgsl", true],
  ["histogram", "src/sim/histogram.wgsl", true],
  ["grid_reset", "src/sim/grid_reset.wgsl", true],
  ["grid_count", "src/sim/grid_count.wgsl", true],
  ["grid_scan", "src/sim/grid_scan.wgsl", true],
  ["grid_scatter", "src/sim/grid_scatter.wgsl", true],
  ["tree_leaf", "src/sim/tree_leaf.wgsl", true],
  ["tree_reduce", "src/sim/tree_reduce.wgsl", true],
  ["particle", "src/render/particle.wgsl", true],
  ["photon", "src/render/photon.wgsl", true],
  ["fields", "src/render/overlays/fields.wgsl", true],
  ["composite", "src/render/overlays/composite.wgsl", false],
  ["metaballs", "src/render/metaballs.wgsl", true],
  ["metaballThreshold", "src/render/metaballThreshold.wgsl", false],
];

for (const [name, path, common] of targets) {
  const body = readFileSync(join(root, path), "utf8");
  const code = (common ? COMMON : "") + body;
  writeFileSync(join(outDir, `${name}.wgsl`), code);
  console.log(`wrote ${name}.wgsl`);
}
