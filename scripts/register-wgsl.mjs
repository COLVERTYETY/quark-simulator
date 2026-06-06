// Registers the `.wgsl?raw` loader hook. Used via:
//   node --import tsx --import ./scripts/register-wgsl.mjs scripts/optimize.ts
import { register } from "node:module";

register(new URL("./wgsl-hooks.mjs", import.meta.url));
