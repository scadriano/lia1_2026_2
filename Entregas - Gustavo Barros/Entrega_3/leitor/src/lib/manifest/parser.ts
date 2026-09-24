import { ManifestError, validateManifest } from "./validator";
import type { ModelManifest } from "./types";

/** Parses raw manifest text into a validated manifest object. */
export function parseManifest(text: string): ModelManifest {
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch (error) {
    throw new ManifestError(
      "The manifest file is not valid JSON.",
      error instanceof Error ? error.message : String(error),
    );
  }
  return validateManifest(json);
}

/**
 * Collects auxiliary file names declared anywhere in the manifest.
 * Generic: any string field whose key ends with `_file` or `_files` counts.
 */
export function collectDeclaredDependencies(manifest: ModelManifest): string[] {
  const found = new Set<string>();

  const walk = (value: unknown, key?: string) => {
    if (typeof value === "string") {
      if (key && (key.endsWith("_file") || key.endsWith("_files"))) found.add(value);
      return;
    }
    if (Array.isArray(value)) {
      value.forEach((item) => walk(item, key));
      return;
    }
    if (typeof value === "object" && value !== null) {
      for (const [childKey, childValue] of Object.entries(value)) {
        walk(childValue, childKey);
      }
    }
  };

  walk(manifest.preprocessing);
  walk(manifest.postprocessing);
  return [...found];
}
