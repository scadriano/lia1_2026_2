import { tensorToNumbers } from "@/lib/onnx/tensor-utils";
import { PipelineError } from "@/lib/preprocessing/types";
import type { ModelManifest } from "@/lib/manifest/types";
import type { InferenceResult, PostprocessingAdapter } from "./types";

function softmax(values: number[]): number[] {
  if (values.length === 0) return [];
  const maxValue = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - maxValue));
  const sum = exponentials.reduce((acc, value) => acc + value, 0);
  if (!Number.isFinite(sum) || sum <= 0) {
    throw new PipelineError("Softmax could not be computed for the model output.");
  }
  return exponentials.map((value) => value / sum);
}

function normalizeLabels(raw: unknown): Map<number, string> {
  const labels = new Map<number, string>();

  if (Array.isArray(raw)) {
    raw.forEach((entry, index) => {
      if (typeof entry === "string") {
        labels.set(index, entry);
      } else if (entry && typeof entry === "object") {
        const item = entry as Record<string, unknown>;
        const id = typeof item.id === "number" ? item.id : index;
        const label =
          typeof item.label === "string"
            ? item.label
            : typeof item.name === "string"
              ? item.name
              : typeof item.class === "string"
                ? item.class
                : undefined;
        if (label) labels.set(id, label);
      }
    });
    return labels;
  }

  if (raw && typeof raw === "object") {
    for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
      const id = Number(key);
      if (!Number.isInteger(id)) continue;
      if (typeof value === "string") {
        labels.set(id, value);
      } else if (value && typeof value === "object") {
        const item = value as Record<string, unknown>;
        const label =
          typeof item.label === "string"
            ? item.label
            : typeof item.name === "string"
              ? item.name
              : typeof item.class === "string"
                ? item.class
                : undefined;
        if (label) labels.set(id, label);
      }
    }
  }

  return labels;
}

export const multiclassClassificationPostprocessor: PostprocessingAdapter = {
  id: "multiclass_classification",

  supports(manifest: ModelManifest) {
    return ["multiclass_classification", "multiclass-classification", "classification"].includes(
      manifest.postprocessing?.type ?? "",
    );
  },

  async postprocess(outputs, context): Promise<InferenceResult> {
    const manifest = context.manifest;
    if (!manifest?.postprocessing) {
      throw new PipelineError("Postprocessing configuration is missing.");
    }

    const declared = manifest.outputs[0]?.name;
    const outputName = declared && outputs[declared] ? declared : Object.keys(outputs)[0];
    const tensor = outputName ? outputs[outputName] : undefined;
    if (!tensor) {
      throw new PipelineError("The classification output tensor was not returned by the model.");
    }

    const raw = tensorToNumbers(tensor);
    if (!raw.length) throw new PipelineError("The classification output is empty.");

    const cfg = manifest.postprocessing as Record<string, unknown>;
    // Support both the original manifest spelling and the more expressive activation field.
    const activation = typeof cfg.activation === "string" ? cfg.activation.toLowerCase() : undefined;
    const applySoftmax = cfg.apply_softmax === true || activation === "softmax";
    const scores = applySoftmax ? softmax(raw) : raw;

    const labelMap = new Map<number, string>();

    // Inline classes remain supported.
    for (const entry of manifest.postprocessing.classes ?? []) {
      labelMap.set(entry.id, entry.label);
    }

    // A labels_file is resolved by the generic package loader and exposed in context.dependencies.
    const labelsFile = typeof cfg.labels_file === "string" ? cfg.labels_file : undefined;
    if (labelsFile) {
      const dependency = context.dependencies[labelsFile];
      if (dependency === undefined) {
        throw new PipelineError(
          `The labels dependency "${labelsFile}" was declared but is not available.`,
        );
      }
      for (const [id, label] of normalizeLabels(dependency)) labelMap.set(id, label);
    }

    const classes = scores
      .map((score, id) => ({
        id,
        label: labelMap.get(id) ?? `Class ${id}`,
        score,
      }))
      .sort((a, b) => b.score - a.score);

    const configuredTopK = Number(cfg.top_k);
    const topK = Number.isInteger(configuredTopK) && configuredTopK > 0 ? configuredTopK : undefined;
    const visibleClasses = topK ? classes.slice(0, topK) : classes;
    const top = classes[0];

    return {
      kind: "classification",
      primaryLabel: top.label,
      primaryScore: top.score,
      classes: visibleClasses,
      rawOutput: raw,
      outputName,
    };
  },
};
