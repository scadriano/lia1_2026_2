import type * as Ort from "onnxruntime-web";
import type { ModelManifest } from "@/lib/manifest/types";
import type { ModelContext } from "@/lib/preprocessing/types";

export interface ScoredClass {
  id: number;
  label: string;
  score: number;
}

export interface InferenceResult {
  kind: "classification" | "regression" | "raw";
  primaryLabel?: string;
  primaryScore?: number;
  classes?: ScoredClass[];
  rawOutput: number[];
  outputName: string;
}

export interface PostprocessingAdapter {
  id: string;
  supports(manifest: ModelManifest): boolean;
  postprocess(
    outputs: Record<string, Ort.Tensor>,
    context: ModelContext,
  ): Promise<InferenceResult>;
}
