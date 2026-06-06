// Node ESM loader hook so the app's Vite-style `import x from "./foo.wgsl?raw"`
// resolves under plain Node (used by the headless optimizer). For any specifier
// ending in `.wgsl?raw` we read the file and expose it as a default string
// export. Everything else falls through to the next loader (e.g. tsx).
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const isWgslRaw = (s) => typeof s === "string" && s.includes(".wgsl?raw");

export async function resolve(specifier, context, nextResolve) {
  if (isWgslRaw(specifier)) {
    const url = new URL(specifier, context.parentURL).href;
    return { url, shortCircuit: true };
  }
  return nextResolve(specifier, context);
}

export async function load(url, context, nextLoad) {
  if (isWgslRaw(url)) {
    const filePath = fileURLToPath(url.split("?")[0]);
    const src = await readFile(filePath, "utf8");
    return {
      format: "module",
      shortCircuit: true,
      source: `export default ${JSON.stringify(src)};`,
    };
  }
  return nextLoad(url, context);
}
