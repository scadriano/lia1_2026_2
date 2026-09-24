import type * as Ort from "onnxruntime-web";

export type OrtModule = typeof Ort;

let modulePromise: Promise<OrtModule> | null = null;

/**
 * Loads ONNX Runtime Web lazily (browser only).
 * Everything stays client-side: no model or data leaves the browser.
 */
export function loadOnnxRuntime(): Promise<OrtModule> {
  if (typeof window === "undefined") {
    return Promise.reject(new Error("ONNX Runtime Web is only available in the browser."));
  }
  if (!modulePromise) {
    modulePromise = import("onnxruntime-web").then((mod) => {
      const ort = mod as unknown as OrtModule;
      try {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
      } catch {
        /* runtime flags are best-effort */
      }
      return ort;
    });
  }
  return modulePromise;
}
