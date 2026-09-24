import { createTensor, describeTensor } from "@/lib/onnx/tensor-utils";
import type { ModelManifest } from "@/lib/manifest/types";
import { PipelineError, type ModelContext, type PreprocessingAdapter } from "../types";
import { asVocabulary, tokenizeImdbWordIndex } from "./imdb-word-index";

const SUPPORTED_TOKENIZERS = new Set(["imdb_word_index"]);

export const textPreprocessingAdapter: PreprocessingAdapter = {
  id: "text",
  inputKind: "text",

  supports(manifest: ModelManifest) {
    return manifest.preprocessing?.type === "text";
  },

  async preprocess(input: unknown, context: ModelContext) {
    const manifest = context.manifest;
    const config = manifest?.preprocessing;
    if (!manifest || !config?.tokenizer || !config.sequence) {
      throw new PipelineError(
        "This model's manifest does not describe a tokenizer and sequence configuration.",
      );
    }
    const tokenizer = config.tokenizer;
    if (!SUPPORTED_TOKENIZERS.has(tokenizer.type)) {
      throw new PipelineError(
        `Tokenizer "${tokenizer.type}" is not supported yet.`,
        `Supported tokenizers: ${[...SUPPORTED_TOKENIZERS].join(", ")}`,
      );
    }
    if (typeof input !== "string" || input.trim().length === 0) {
      throw new PipelineError("Enter some text before running inference.");
    }

    const vocabFile = tokenizer.vocabulary_file;
    if (!vocabFile) {
      throw new PipelineError(`The manifest tokenizer is missing "vocabulary_file".`);
    }
    const rawVocab = context.dependencies[vocabFile];
    if (rawVocab === undefined) {
      throw new PipelineError(`The required dependency "${vocabFile}" was not loaded.`);
    }
    const vocabulary = asVocabulary(rawVocab, vocabFile);

    const result = tokenizeImdbWordIndex(input, vocabulary, tokenizer, config.sequence);

    const spec = manifest.inputs[0];
    const sessionInput = context.inputs.find((meta) => meta.name === spec?.name) ?? context.inputs[0];
    const targetName = spec?.name ?? sessionInput?.name;
    if (!targetName) {
      throw new PipelineError("The model does not expose any input tensor to feed.");
    }
    const dtype = spec?.dtype ?? sessionInput?.dtype ?? "int32";
    const dims = [1, config.sequence.max_length];

    const tensor = createTensor(context.ort, dtype, result.padded, dims);

    const preview = (values: number[], head = 24) =>
      `[${values.slice(0, head).join(", ")}${values.length > head ? ", …" : ""}]`;

    return {
      feeds: { [targetName]: tensor },
      steps: [
        { label: "Original text", value: input },
        { label: "Tokens", value: JSON.stringify(result.tokens) },
        { label: "Token IDs", value: preview(result.ids, result.ids.length) },
        {
          label: `Padding (${config.sequence.padding ?? "pre"}, max_length ${config.sequence.max_length})`,
          value: preview(result.padded, 40),
        },
        { label: "Tensor", value: describeTensor(tensor) },
      ],
    };
  },
};
