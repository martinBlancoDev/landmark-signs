import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "./", // relative asset URLs: the build works from any sub-path
  optimizeDeps: {
    // onnxruntime-web finds its .wasm next to its own module (new URL(..., import.meta.url)); pre-bundling breaks it
    exclude: ["onnxruntime-web"],
  },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 1024,
  },
  test: {
    environment: "node",
    include: ["test/**/*.test.ts"],
    testTimeout: 60_000,
    silent: false, // print the measured parity numbers
  },
});
