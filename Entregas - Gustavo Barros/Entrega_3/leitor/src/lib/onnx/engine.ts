import type * as Ort from "onnxruntime-web";
import { findPreprocessingAdapter } from "@/lib/preprocessing/registry";
import { findPostprocessingAdapter } from "@/lib/postprocessing/registry";
import { PipelineError, type ModelContext, type PreprocessingStep } from "@/lib/preprocessing/types";
import type { InferenceResult } from "@/lib/postprocessing/types";
import { describeTensor } from "./tensor-utils";

export interface TensorSnapshot {
  name: string;
  dtype: string;
  shape: number[];
  description: string;
}

export interface InferenceRun {
  status: "success";
  result: InferenceResult;
  steps: PreprocessingStep[];
  inputTensors: TensorSnapshot[];
  outputTensors: TensorSnapshot[];
  durationMs: number;
  timestamp: number;
}

function snapshot(name: string, tensor: Ort.Tensor): TensorSnapshot {
  return {
    name,
    dtype: tensor.type,
    shape: [...tensor.dims],
    description: describeTensor(tensor),
  };
}

export async function runRawSession(
  context: ModelContext,
  feeds: Record<string, Ort.Tensor>,
): Promise<{ outputs: Record<string, Ort.Tensor>; durationMs: number }> {
  const started = performance.now();
  try {
    const outputs = (await context.session.run(feeds)) as Record<string, Ort.Tensor>;
    return { outputs, durationMs: performance.now() - started };
  } catch (error) {
    throw new PipelineError(
      "The model failed while running inference.",
      error instanceof Error ? error.message : String(error),
    );
  }
}

/** Manifest-driven pipeline: preprocess -> run -> postprocess. */
export async function runSemanticInference(
  context: ModelContext,
  input: unknown,
): Promise<InferenceRun> {
  const manifest = context.manifest;
  if (!manifest) {
    throw new PipelineError(
      "Semantic inference requires a model manifest.",
      "Load a model.json describing inputs, preprocessing and postprocessing, or use Raw Tensor mode.",
    );
  }

  const preprocessor = findPreprocessingAdapter(manifest);
  if (!preprocessor) {
    throw new PipelineError(
      `No preprocessing adapter supports "${manifest.preprocessing?.type ?? "none"}".`,
      "Use Raw Tensor mode, or add an adapter for this preprocessing type.",
    );
  }
  const postprocessor = findPostprocessingAdapter(manifest);
  if (!postprocessor) {
    throw new PipelineError(
      `No postprocessing adapter supports "${manifest.postprocessing?.type ?? "none"}".`,
      "Use Raw Tensor mode, or add an adapter for this postprocessing type.",
    );
  }

  const prepared = await preprocessor.preprocess(input, context);
  const { outputs, durationMs } = await runRawSession(context, prepared.feeds);
  const result = await postprocessor.postprocess(outputs, context);

  return {
    status: "success",
    result,
    steps: prepared.steps,
    inputTensors: Object.entries(prepared.feeds).map(([name, tensor]) => snapshot(name, tensor)),
    outputTensors: Object.entries(outputs).map(([name, tensor]) => snapshot(name, tensor)),
    durationMs,
    timestamp: Date.now(),
  };
}
