import { defineConfig } from "vite";

// Relative base ("./") so the built bundle works when served from any path,
// including a GitHub Pages project subpath (https://user.github.io/<repo>/)
// without having to hardcode the repo name.
export default defineConfig({
  base: "./",
  server: {
    port: 5173,
  },
  build: {
    target: "esnext",
  },
  assetsInclude: ["**/*.wgsl"],
});
