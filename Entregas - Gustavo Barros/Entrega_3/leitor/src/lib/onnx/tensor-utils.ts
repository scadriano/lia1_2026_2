import type * as Ort from "onnxruntime-web";
import type { DimValue } from "@/lib/manifest/types";

/** ONNX Runtime reports unknown dimensions as `unk__87`, `batch`, `None`, etc. */
export function isDynamicDim(dim: DimValue): boolean {
  if (typeof dim === "number") return dim <= 0;
  return true;
}

export function formatDim(dim: DimValue, manifestDim?: DimValue): string {
  if (typeof dim === "number" && dim > 0) return String(dim);
  if (typeof manifestDim === "string") return manifestDim;
  if (typeof dim === "string" && /^(batch|sequence|channels|height|width)$/i.test(dim)) {
    return dim.toLowerCase();
  }
  return "dynamic";
}

export function formatShape(shape: DimValue[] | undefined, manifestShape?: DimValue[]): string {
  if (!shape || shape.length === 0) return "unknown";
  return `[${shape.map((dim, i) => formatDim(dim, manifestShape?.[i])).join(", ")}]`;
}

const TYPED_ARRAY_FACTORIES: Record<string, (values: number[]) => Ort.Tensor.DataType> = {
  int32: (values) => Int32Array.from(values),
  uint32: (values) => Uint32Array.from(values),
  int16: (values) => Int16Array.from(values),
  uint16: (values) => Uint16Array.from(values),
  int8: (values) => Int8Array.from(values),
  uint8: (values) => Uint8Array.from(values),
  float32: (values) => Float32Array.from(values),
  float64: (values) => Float64Array.from(values),
  int64: (values) => BigInt64Array.from(values.map((v) => BigInt(Math.round(v)))),
  uint64: (values) => BigUint64Array.from(values.map((v) => BigInt(Math.round(v)))),
  bool: (values) => Uint8Array.from(values.map((v) => (v ? 1 : 0))),
};

export function supportedDtypes(): string[] {
  return Object.keys(TYPED_ARRAY_FACTORIES);
}

/** Builds a tensor of the requested ONNX dtype from flat numeric data. */
export function createTensor(
  ort: typeof Ort,
  dtype: string,
  values: number[],
  dims: number[],
): Ort.Tensor {
  const factory = TYPED_ARRAY_FACTORIES[dtype];
  if (!factory) {
    throw new Error(
      `Unsupported tensor dtype "${dtype}". Supported: ${supportedDtypes().join(", ")}.`,
    );
  }
  const expected = dims.reduce((acc, dim) => acc * dim, 1);
  if (values.length !== expected) {
    throw new Error(
      `Shape [${dims.join(", ")}] needs ${expected} values but ${values.length} were provided.`,
    );
  }
  return new ort.Tensor(dtype as Ort.Tensor.Type, factory(values), dims);
}

/** Flattens a nested JSON array and reports its inferred shape. */
export function flattenNested(value: unknown): { values: number[]; dims: number[] } {
  const dims: number[] = [];
  let cursor: unknown = value;
  while (Array.isArray(cursor)) {
    dims.push(cursor.length);
    cursor = cursor[0];
  }
  const values: number[] = [];
  const walk = (node: unknown) => {
    if (Array.isArray(node)) {
      node.forEach(walk);
      return;
    }
    if (typeof node === "boolean") {
      values.push(node ? 1 : 0);
      return;
    }
    if (typeof node !== "number" || Number.isNaN(node)) {
      throw new Error(`Tensor data must contain only numbers. Found: ${JSON.stringify(node)}`);
    }
    values.push(node);
  };
  walk(value);
  return { values, dims };
}

export function tensorToNumbers(tensor: Ort.Tensor): number[] {
  const data = tensor.data;
  if (data instanceof BigInt64Array || data instanceof BigUint64Array) {
    return Array.from(data, (v) => Number(v));
  }
  if (typeof data === "string" || data instanceof Array) {
    return Array.from(data as ArrayLike<unknown>, (v) => Number(v));
  }
  return Array.from(data as ArrayLike<number>, (v) => Number(v));
}

export function describeTensor(tensor: Ort.Tensor): string {
  return `${tensor.type} [${tensor.dims.join(", ")}]`;
}
