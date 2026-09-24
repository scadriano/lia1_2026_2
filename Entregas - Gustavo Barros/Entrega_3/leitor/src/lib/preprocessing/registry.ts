import type { ModelManifest } from "@/lib/manifest/types";
import type { PreprocessingAdapter } from "./types";
import { textPreprocessingAdapter } from "./text/text-adapter";
import { imagePreprocessingAdapter } from "./image/image-adapter";

const adapters: PreprocessingAdapter[] = [textPreprocessingAdapter, imagePreprocessingAdapter];

export function registerPreprocessingAdapter(adapter: PreprocessingAdapter): void {
  adapters.push(adapter);
}

export function listPreprocessingAdapters(): readonly PreprocessingAdapter[] {
  return adapters;
}

export function findPreprocessingAdapter(
  manifest: ModelManifest | undefined,
): PreprocessingAdapter | undefined {
  if (!manifest) return undefined;
  return adapters.find((adapter) => adapter.supports(manifest));
}
