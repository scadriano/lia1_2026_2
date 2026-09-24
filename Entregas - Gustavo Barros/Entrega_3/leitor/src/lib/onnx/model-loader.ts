import { collectDeclaredDependencies, parseManifest } from "@/lib/manifest/parser";
import { ManifestError } from "@/lib/manifest/validator";
import type { ModelManifest } from "@/lib/manifest/types";
import { readOnnxFileInfo, type OnnxFileInfo } from "./model-info";

export interface LoadedFileInfo {
  name: string;
  size: number;
  role: "model" | "manifest" | "dependency" | "unused";
  status: "ok" | "missing" | "error";
  message?: string;
}

export interface DependencyEntry {
  name: string;
  status: "loaded" | "missing" | "error";
  size?: number;
  message?: string;
}

export interface LoadedModelPackage {
  modelFileName: string;
  modelBytes: ArrayBuffer;
  modelSize: number;
  onnxFileInfo: OnnxFileInfo;
  manifest?: ModelManifest;
  manifestFileName?: string;
  dependencies: Record<string, unknown>;
  dependencyEntries: DependencyEntry[];
  files: LoadedFileInfo[];
}

export class PackageError extends Error {
  readonly details: string;
  constructor(message: string, details = "") {
    super(message);
    this.name = "PackageError";
    this.details = details;
  }
}

const MANIFEST_NAMES = ["model.json", "manifest.json"];

function baseName(file: File): string {
  const path = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
  const source = path && path.length > 0 ? path : file.name;
  return source.split("/").pop() ?? file.name;
}

/**
 * Builds a model package from arbitrary user-selected files.
 * Generic: the `.onnx` file is detected by extension, the manifest by name,
 * and auxiliary files only by what the manifest declares.
 */
export async function buildModelPackage(
  fileList: File[],
  onProgress?: (message: string) => void,
): Promise<LoadedModelPackage> {
  const files = new Map<string, File>();
  for (const file of fileList) files.set(baseName(file), file);

  const onnxEntry = [...files.entries()].find(([name]) => name.toLowerCase().endsWith(".onnx"));
  if (!onnxEntry) {
    throw new PackageError(
      "No .onnx file was found in the selected files.",
      `Selected: ${[...files.keys()].join(", ") || "nothing"}`,
    );
  }

  onProgress?.("Reading model file...");
  const [modelFileName, modelFile] = onnxEntry;
  const modelBytes = await modelFile.arrayBuffer();
  if (modelBytes.byteLength === 0) {
    throw new PackageError(`The file "${modelFileName}" is empty.`);
  }
  const onnxFileInfo = readOnnxFileInfo(modelBytes);

  const fileReport: LoadedFileInfo[] = [
    { name: modelFileName, size: modelFile.size, role: "model", status: "ok" },
  ];

  const manifestName = [...files.keys()].find((name) =>
    MANIFEST_NAMES.includes(name.toLowerCase()),
  );

  let manifest: ModelManifest | undefined;
  if (manifestName) {
    onProgress?.("Reading manifest...");
    const text = await files.get(manifestName)!.text();
    try {
      manifest = parseManifest(text);
      fileReport.push({
        name: manifestName,
        size: files.get(manifestName)!.size,
        role: "manifest",
        status: "ok",
      });
    } catch (error) {
      const manifestError =
        error instanceof ManifestError
          ? error
          : new ManifestError("The manifest could not be read.", String(error));
      fileReport.push({
        name: manifestName,
        size: files.get(manifestName)!.size,
        role: "manifest",
        status: "error",
        message: manifestError.message,
      });
      throw new PackageError(manifestError.message, manifestError.details);
    }
  }

  const dependencies: Record<string, unknown> = {};
  const dependencyEntries: DependencyEntry[] = [];

  if (manifest) {
    const declared = collectDeclaredDependencies(manifest);
    for (const depName of declared) {
      onProgress?.(`Loading dependency ${depName}...`);
      const file = files.get(depName);
      if (!file) {
        dependencyEntries.push({
          name: depName,
          status: "missing",
          message: "required dependency missing",
        });
        fileReport.push({
          name: depName,
          size: 0,
          role: "dependency",
          status: "missing",
          message: "required dependency missing",
        });
        continue;
      }
      try {
        const text = await file.text();
        dependencies[depName] = depName.toLowerCase().endsWith(".json")
          ? JSON.parse(text)
          : text;
        dependencyEntries.push({ name: depName, status: "loaded", size: file.size });
        fileReport.push({ name: depName, size: file.size, role: "dependency", status: "ok" });
      } catch (error) {
        const message = `Could not read "${depName}": ${
          error instanceof Error ? error.message : String(error)
        }`;
        dependencyEntries.push({ name: depName, status: "error", size: file.size, message });
        fileReport.push({
          name: depName,
          size: file.size,
          role: "dependency",
          status: "error",
          message,
        });
      }
    }
  }

  const accounted = new Set(fileReport.map((entry) => entry.name));
  for (const [name, file] of files) {
    if (!accounted.has(name)) {
      fileReport.push({
        name,
        size: file.size,
        role: "unused",
        status: "ok",
        message: "not referenced by the manifest",
      });
    }
  }

  const missing = dependencyEntries.filter((entry) => entry.status === "missing");
  if (missing.length > 0) {
    throw new PackageError(
      `Missing required ${missing.length === 1 ? "dependency" : "dependencies"}: ${missing
        .map((entry) => entry.name)
        .join(", ")}.`,
      "The manifest declares these auxiliary files. Select them together with the model.",
    );
  }

  return {
    modelFileName,
    modelBytes,
    modelSize: modelFile.size,
    onnxFileInfo,
    manifest,
    manifestFileName: manifestName,
    dependencies,
    dependencyEntries,
    files: fileReport,
  };
}
