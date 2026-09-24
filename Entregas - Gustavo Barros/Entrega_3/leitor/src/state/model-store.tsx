import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode } from "react";
import type * as Ort from "onnxruntime-web";
import { buildModelPackage, type LoadedFileInfo, type LoadedModelPackage } from "@/lib/onnx/model-loader";
import { createSession, releaseSession } from "@/lib/onnx/session";
import type { ModelContext, TensorMetadata } from "@/lib/preprocessing/types";
import type { InferenceRun } from "@/lib/onnx/engine";
import { toFriendlyError, type FriendlyError } from "@/lib/errors";

export type RuntimeStatus = "idle" | "loading" | "ready" | "error";

export interface LastInferenceSummary {
  status: "success" | "error";
  timestamp: number;
  durationMs?: number;
  inputShape?: string;
  outputShape?: string;
  message?: string;
  source: "semantic" | "raw";
}

export type ModelPackageInfo = Omit<LoadedModelPackage, "modelBytes">;

interface ModelStoreValue {
  runtimeStatus: RuntimeStatus;
  loadingMessage: string | null;
  error: FriendlyError | null;
  files: LoadedFileInfo[];
  pkg: ModelPackageInfo | null;
  context: ModelContext | null;
  inputs: TensorMetadata[];
  outputs: TensorMetadata[];
  lastRun: InferenceRun | null;
  lastInference: LastInferenceSummary | null;
  loadFiles: (files: File[]) => Promise<void>;
  unload: () => Promise<void>;
  setLastRun: (run: InferenceRun | null) => void;
  recordInference: (summary: LastInferenceSummary) => void;
  clearError: () => void;
}

const ModelStoreContext = createContext<ModelStoreValue | null>(null);

export function ModelStoreProvider({ children }: { children: ReactNode }) {
  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus>("idle");
  const [loadingMessage, setLoadingMessage] = useState<string | null>(null);
  const [error, setError] = useState<FriendlyError | null>(null);
  const [files, setFiles] = useState<LoadedFileInfo[]>([]);
  const [pkg, setPkg] = useState<ModelPackageInfo | null>(null);
  const [context, setContext] = useState<ModelContext | null>(null);
  const [lastRun, setLastRun] = useState<InferenceRun | null>(null);
  const [lastInference, setLastInference] = useState<LastInferenceSummary | null>(null);
  const sessionRef = useRef<Ort.InferenceSession | null>(null);

  const unload = useCallback(async () => {
    const session = sessionRef.current;
    sessionRef.current = null;
    setContext(null);
    setPkg(null);
    setFiles([]);
    setLastRun(null);
    setLastInference(null);
    setError(null);
    setLoadingMessage(null);
    setRuntimeStatus("idle");
    await releaseSession(session);
  }, []);

  const loadFiles = useCallback(
    async (selected: File[]) => {
      await unload();
      setRuntimeStatus("loading");
      setError(null);
      try {
        setLoadingMessage("Loading model...");
        const built = await buildModelPackage(selected, setLoadingMessage);
        setFiles(built.files);

        setLoadingMessage("Initializing ONNX Runtime...");
        const created = await createSession(built.modelBytes);
        sessionRef.current = created.session;

        const { modelBytes: _bytes, ...info } = built;
        setPkg(info);
        setContext({
          ort: created.ort,
          session: created.session,
          manifest: built.manifest,
          dependencies: built.dependencies,
          inputs: created.inputs,
          outputs: created.outputs,
        });
        setLoadingMessage(null);
        setRuntimeStatus("ready");
      } catch (caught) {
        setRuntimeStatus("error");
        setLoadingMessage(null);
        setError(toFriendlyError(caught, "The model package could not be loaded."));
      }
    },
    [unload],
  );

  const value = useMemo<ModelStoreValue>(
    () => ({
      runtimeStatus,
      loadingMessage,
      error,
      files,
      pkg,
      context,
      inputs: context?.inputs ?? [],
      outputs: context?.outputs ?? [],
      lastRun,
      lastInference,
      loadFiles,
      unload,
      setLastRun,
      recordInference: setLastInference,
      clearError: () => setError(null),
    }),
    [runtimeStatus, loadingMessage, error, files, pkg, context, lastRun, lastInference, loadFiles, unload],
  );

  return <ModelStoreContext.Provider value={value}>{children}</ModelStoreContext.Provider>;
}

export function useModelStore(): ModelStoreValue {
  const store = useContext(ModelStoreContext);
  if (!store) throw new Error("useModelStore must be used inside ModelStoreProvider");
  return store;
}
