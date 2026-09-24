export type DimValue = number | string;

export interface ManifestTensorSpec {
  name: string;
  dtype: string;
  shape: DimValue[];
  semantic?: string;
  description?: string;
}

export interface TokenizerConfig {
  type: string;
  lowercase?: boolean;
  split?: string;
  vocabulary_file?: string;
  vocabulary_size?: number;
  index_offset?: number;
  unknown_token?: number;
  padding_token?: number;
}

export interface SequenceConfig {
  max_length: number;
  padding?: "pre" | "post";
  truncation?: "pre" | "post";
}

export interface PreprocessingConfig {
  type: string;
  tokenizer?: TokenizerConfig;
  sequence?: SequenceConfig;
  [key: string]: unknown;
}

export interface ClassDefinition {
  id: number;
  label: string;
}

export interface PostprocessingConfig {
  type: string;
  threshold?: number;
  classes?: ClassDefinition[];
  [key: string]: unknown;
}

export interface ModelManifest {
  manifest_version: string;
  model: {
    name: string;
    description?: string;
    format: string;
    task: string;
  };
  runtime?: {
    recommended?: string;
    opset?: number;
  };
  inputs: ManifestTensorSpec[];
  outputs: ManifestTensorSpec[];
  preprocessing?: PreprocessingConfig;
  postprocessing?: PostprocessingConfig;
}

export const SUPPORTED_MANIFEST_VERSIONS = ["1.0"] as const;
