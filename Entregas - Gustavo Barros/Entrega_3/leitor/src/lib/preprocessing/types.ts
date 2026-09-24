import type * as Ort from "onnxruntime-web";
import type { ModelManifest } from "@/lib/manifest/types";
import type { OrtModule } from "@/lib/onnx/runtime";

export interface TensorMetadata {
  name: string;
  dtype: string;
  shape: (number | string)[];
}

export interface ModelContext {
  ort: OrtModule;
  session: Ort.InferenceSession;
  manifest?: ModelManifest;
  /** Auxiliary files declared by the manifest, keyed by file name. */
  dependencies: Record<string, unknown>;
  inputs: TensorMetadata[];
  outputs: TensorMetadata[];
}

/** A step of the preprocessing pipeline, shown in the UI for debugging. */
export interface PreprocessingStep {
  label: string;
  value: string;
}

export interface PreparedInput {
  feeds: Record<string, Ort.Tensor>;
  steps: PreprocessingStep[];
}

export interface PreprocessingAdapter {
  id: string;
  /** UI kind the Inference screen should render for this adapter. */
  inputKind: "text" | "numeric" | "image" | "tabular";
  supports(manifest: ModelManifest): boolean;
  preprocess(input: unknown, context: ModelContext): Promise<PreparedInput>;
}

export class PipelineError extends Error {
  readonly details: string;
  constructor(message: string, details = "") {
    super(message);
    this.name = "PipelineError";
    this.details = details;
  }
}
