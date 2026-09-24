import { tensorToNumbers } from "@/lib/onnx/tensor-utils";
import { PipelineError } from "@/lib/preprocessing/types";
import type { ModelManifest } from "@/lib/manifest/types";
import type { InferenceResult, PostprocessingAdapter, ScoredClass } from "./types";

export const binaryClassificationPostprocessor: PostprocessingAdapter = {
  id: "binary_classification",

  supports(manifest: ModelManifest) {
    return manifest.postprocessing?.type === "binary_classification";
  },

  async postprocess(outputs, context): Promise<InferenceResult> {
    const manifest = context.manifest;
    const config = manifest?.postprocessing;
    if (!manifest || !config) {
      throw new PipelineError("No postprocessing configuration is available for this model.");
    }

    const declared = manifest.outputs[0]?.name;
    const outputName =
      declared && outputs[declared] ? declared : Object.keys(outputs)[0];
    const tensor = outputName ? outputs[outputName] : undefined;
    if (!tensor) {
      throw new PipelineError(
        `The expected output "${declared ?? "unknown"}" was not returned by the model.`,
        `Available outputs: ${Object.keys(outputs).join(", ") || "none"}`,
      );
    }

    const raw = tensorToNumbers(tensor);
    const probability = raw[0];
    if (typeof probability !== "number" || Number.isNaN(probability)) {
      throw new PipelineError("The model output did not contain a usable probability value.");
    }

    const threshold = config.threshold ?? 0.5;
    const classes = config.classes ?? [
      { id: 0, label: "Class 0" },
      { id: 1, label: "Class 1" },
    ];
    const negative = classes.find((entry) => entry.id === 0) ?? classes[0];
    const positive = classes.find((entry) => entry.id === 1) ?? classes[1];

    const isPositive = probability >= threshold;
    const chosen = isPositive ? positive : negative;

    const scored: ScoredClass[] = [
      { id: negative.id, label: negative.label, score: 1 - probability },
      { id: positive.id, label: positive.label, score: probability },
    ];

    return {
      kind: "classification",
      primaryLabel: chosen.label,
      primaryScore: isPositive ? probability : 1 - probability,
      classes: scored,
      rawOutput: raw,
      outputName: outputName!,
    };
  },
};
