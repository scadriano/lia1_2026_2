import type * as Ort from "onnxruntime-web";
import { loadOnnxRuntime, type OrtModule } from "./runtime";
import type { TensorMetadata } from "@/lib/preprocessing/types";

export class SessionError extends Error {
  readonly details: string;
  constructor(message: string, details = "") {
    super(message);
    this.name = "SessionError";
    this.details = details;
  }
}

export interface CreatedSession {
  ort: OrtModule;
  session: Ort.InferenceSession;
  inputs: TensorMetadata[];
  outputs: TensorMetadata[];
}

const TYPE_ALIASES: Record<string, string> = {
  "tensor(int32)": "int32",
  "tensor(int64)": "int64",
  "tensor(float)": "float32",
  "tensor(double)": "float64",
  "tensor(bool)": "bool",
  "tensor(string)": "string",
};

function normalizeDtype(raw: unknown): string {
  if (typeof raw !== "string") return "unknown";
  return TYPE_ALIASES[raw] ?? raw.replace(/^tensor\((.*)\)$/, "$1");
}

interface RawValueMetadata {
  name?: string;
  type?: unknown;
  shape?: unknown[];
  isTensor?: boolean;
}

function readMetadata(
  raw: unknown,
  fallbackNames: readonly string[],
): TensorMetadata[] {
  if (Array.isArray(raw) && raw.length > 0) {
    return raw.map((entry, index) => {
      const meta = entry as RawValueMetadata;
      const shape = Array.isArray(meta.shape) ? meta.shape : [];
      return {
        name: meta.name ?? fallbackNames[index] ?? `input_${index}`,
        dtype: normalizeDtype(meta.type),
        shape: shape.map((dim) => (typeof dim === "number" ? dim : String(dim))),
      };
    });
  }
  return fallbackNames.map((name) => ({ name, dtype: "unknown", shape: [] }));
}

/** Creates an InferenceSession from raw model bytes, fully in the browser. */
export async function createSession(modelBytes: ArrayBuffer): Promise<CreatedSession> {
  const ort = await loadOnnxRuntime();
  let session: Ort.InferenceSession;
  try {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  } catch (error) {
    throw new SessionError(
      "The ONNX model could not be loaded by ONNX Runtime Web.",
      error instanceof Error ? error.message : String(error),
    );
  }

  const withMeta = session as unknown as {
    inputMetadata?: unknown;
    outputMetadata?: unknown;
  };

  return {
    ort,
    session,
    inputs: readMetadata(withMeta.inputMetadata, session.inputNames),
    outputs: readMetadata(withMeta.outputMetadata, session.outputNames),
  };
}

export async function releaseSession(session: Ort.InferenceSession | null): Promise<void> {
  if (!session) return;
  try {
    await session.release();
  } catch {
    /* releasing a dead session is not an error worth surfacing */
  }
}
