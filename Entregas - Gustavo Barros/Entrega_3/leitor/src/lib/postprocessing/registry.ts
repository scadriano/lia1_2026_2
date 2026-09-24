import type { ModelManifest } from "@/lib/manifest/types";
import type { PostprocessingAdapter } from "./types";
import { binaryClassificationPostprocessor } from "./binary-classification";
import { multiclassClassificationPostprocessor } from "./multiclass-classification";

const adapters: PostprocessingAdapter[] = [binaryClassificationPostprocessor, multiclassClassificationPostprocessor];

export function registerPostprocessingAdapter(adapter: PostprocessingAdapter): void {
  adapters.push(adapter);
}

export function listPostprocessingAdapters(): readonly PostprocessingAdapter[] {
  return adapters;
}

export function findPostprocessingAdapter(
  manifest: ModelManifest | undefined,
): PostprocessingAdapter | undefined {
  if (!manifest) return undefined;
  return adapters.find((adapter) => adapter.supports(manifest));
}
