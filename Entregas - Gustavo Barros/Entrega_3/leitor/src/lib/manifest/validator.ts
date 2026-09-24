import {
  SUPPORTED_MANIFEST_VERSIONS,
  type ManifestTensorSpec,
  type ModelManifest,
} from "./types";

export class ManifestError extends Error {
  readonly details: string;
  constructor(message: string, details = "") {
    super(message);
    this.name = "ManifestError";
    this.details = details;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseTensorSpecs(raw: unknown, field: string): ManifestTensorSpec[] {
  if (!Array.isArray(raw)) {
    throw new ManifestError(
      `The manifest field "${field}" must be a list of tensor descriptions.`,
      `Received: ${JSON.stringify(raw)}`,
    );
  }
  return raw.map((entry, index) => {
    if (!isRecord(entry) || typeof entry["name"] !== "string") {
      throw new ManifestError(
        `Entry ${index} of "${field}" is missing a tensor name.`,
        JSON.stringify(entry),
      );
    }
    const shape = Array.isArray(entry["shape"]) ? (entry["shape"] as unknown[]) : [];
    return {
      name: entry["name"],
      dtype: typeof entry["dtype"] === "string" ? entry["dtype"] : "unknown",
      shape: shape.map((dim) => (typeof dim === "number" ? dim : String(dim))),
      semantic: typeof entry["semantic"] === "string" ? entry["semantic"] : undefined,
      description:
        typeof entry["description"] === "string" ? entry["description"] : undefined,
    };
  });
}

/** Validates an already-parsed JSON value and returns a typed manifest. */
export function validateManifest(raw: unknown): ModelManifest {
  if (!isRecord(raw)) {
    throw new ManifestError("The manifest file is not a JSON object.");
  }

  const version = raw["manifest_version"];
  if (typeof version !== "string") {
    throw new ManifestError(`The manifest is missing "manifest_version".`);
  }
  if (!SUPPORTED_MANIFEST_VERSIONS.includes(version as "1.0")) {
    throw new ManifestError(
      `Manifest version ${version} is not supported.`,
      `Supported versions: ${SUPPORTED_MANIFEST_VERSIONS.join(", ")}`,
    );
  }

  const model = raw["model"];
  if (!isRecord(model) || typeof model["name"] !== "string") {
    throw new ManifestError(`The manifest is missing a "model.name" field.`);
  }
  if (typeof model["task"] !== "string") {
    throw new ManifestError(`The manifest is missing a "model.task" field.`);
  }

  const runtimeRaw = raw["runtime"];
  const runtime = isRecord(runtimeRaw)
    ? {
        recommended:
          typeof runtimeRaw["recommended"] === "string"
            ? runtimeRaw["recommended"]
            : undefined,
        opset: typeof runtimeRaw["opset"] === "number" ? runtimeRaw["opset"] : undefined,
      }
    : undefined;

  const preprocessingRaw = raw["preprocessing"];
  const postprocessingRaw = raw["postprocessing"];

  if (preprocessingRaw !== undefined && !isRecord(preprocessingRaw)) {
    throw new ManifestError(`"preprocessing" must be an object when present.`);
  }
  if (postprocessingRaw !== undefined && !isRecord(postprocessingRaw)) {
    throw new ManifestError(`"postprocessing" must be an object when present.`);
  }

  return {
    manifest_version: version,
    model: {
      name: model["name"],
      description:
        typeof model["description"] === "string" ? model["description"] : undefined,
      format: typeof model["format"] === "string" ? model["format"] : "onnx",
      task: model["task"],
    },
    runtime,
    inputs: parseTensorSpecs(raw["inputs"] ?? [], "inputs"),
    outputs: parseTensorSpecs(raw["outputs"] ?? [], "outputs"),
    preprocessing: preprocessingRaw as ModelManifest["preprocessing"],
    postprocessing: postprocessingRaw as ModelManifest["postprocessing"],
  };
}
