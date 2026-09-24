import { PipelineError } from "../types";
import type { SequenceConfig, TokenizerConfig } from "@/lib/manifest/types";

export interface TokenizerResult {
  tokens: string[];
  ids: number[];
  padded: number[];
}

export type Vocabulary = Record<string, number>;

export function asVocabulary(raw: unknown, fileName: string): Vocabulary {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw new PipelineError(
      `The vocabulary file "${fileName}" must be a JSON object mapping words to indices.`,
    );
  }
  return raw as Vocabulary;
}

/**
 * Keras-style `imdb_word_index` tokenizer, driven entirely by manifest values.
 * Deliberately does not strip punctuation, stem or lemmatize: it reproduces
 * `text.toLowerCase().split(/\s+/)` exactly.
 */
export function tokenizeImdbWordIndex(
  text: string,
  vocabulary: Vocabulary,
  tokenizer: TokenizerConfig,
  sequence: SequenceConfig,
): TokenizerResult {
  const lowercase = tokenizer.lowercase !== false;
  const indexOffset = tokenizer.index_offset ?? 0;
  const unknownToken = tokenizer.unknown_token ?? 0;
  const paddingToken = tokenizer.padding_token ?? 0;
  const vocabularySize = tokenizer.vocabulary_size ?? Number.POSITIVE_INFINITY;
  const maxLength = sequence.max_length;
  const padding = sequence.padding ?? "pre";
  const truncation = sequence.truncation ?? "pre";

  if (!Number.isFinite(maxLength) || maxLength <= 0) {
    throw new PipelineError(`The manifest sequence "max_length" is invalid: ${maxLength}.`);
  }

  const source = lowercase ? text.toLowerCase() : text;
  const tokens = source.split(/\s+/).filter((token) => token.length > 0);

  const ids = tokens.map((token) => {
    const raw = vocabulary[token];
    if (typeof raw !== "number") return unknownToken;
    const index = raw + indexOffset;
    return index >= vocabularySize ? unknownToken : index;
  });

  let sequenceIds = ids;
  if (ids.length > maxLength) {
    sequenceIds =
      truncation === "pre" ? ids.slice(ids.length - maxLength) : ids.slice(0, maxLength);
  }

  const padCount = maxLength - sequenceIds.length;
  const pad = new Array<number>(Math.max(padCount, 0)).fill(paddingToken);
  const padded = padding === "pre" ? [...pad, ...sequenceIds] : [...sequenceIds, ...pad];

  return { tokens, ids, padded };
}
