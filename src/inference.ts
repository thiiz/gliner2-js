/**
 * ONNX Model Inference - loads and runs the GLiNER2 model.
 *
 * This module wraps onnxruntime-node for efficient inference.
 */

import * as ort from 'onnxruntime-node';
import * as fs from 'node:fs';
import { AutoTokenizer, type PreTrainedTokenizer } from '@huggingface/transformers';

export interface ModelConfig {
  maxWidth: number;
  hiddenSize: number;
}

export interface InferenceResult {
  lastHiddenState: Float32Array;
  shape: number[];
}

export interface EncodedInput {
  inputIds: bigint[];
  attentionMask: bigint[];
  tokens: string[];
}

/**
 * ONNX Model Runner for GLiNER2.
 */
export class ModelRunner {
  private session: ort.InferenceSession | null = null;
  private config: ModelConfig;
  private hfTokenizer: PreTrainedTokenizer | null = null;

  constructor(config: Partial<ModelConfig> = {}) {
    this.config = {
      maxWidth: config.maxWidth ?? 8,
      hiddenSize: config.hiddenSize ?? 768,
    };
  }

  /**
   * Load ONNX model from file path.
   */
  async load(modelPath: string): Promise<void> {
    if (!fs.existsSync(modelPath)) {
      throw new Error(`Model file not found: ${modelPath}`);
    }

    this.session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ['cpu'],
      graphOptimizationLevel: 'all',
    });
  }

  /**
   * Load tokenizer from a directory containing tokenizer.json and related files.
   * Uses @huggingface/transformers for proper SentencePiece/Unigram support.
   */
  async loadTokenizer(tokenizerDir: string): Promise<void> {
    // Check if it's a file or directory
    let dir = tokenizerDir;
    if (tokenizerDir.endsWith('.json')) {
      dir = tokenizerDir.replace(/[/\\][^/\\]+\.json$/, '');
    }

    if (!fs.existsSync(dir)) {
      throw new Error(`Tokenizer directory not found: ${dir}`);
    }

    // Load tokenizer using HuggingFace transformers.js
    this.hfTokenizer = await AutoTokenizer.from_pretrained(dir, {
      local_files_only: true,
    });
  }

  /**
   * Get the loaded HuggingFace tokenizer.
   */
  getHFTokenizer(): PreTrainedTokenizer {
    if (!this.hfTokenizer) {
      throw new Error('Tokenizer not loaded. Call loadTokenizer() first.');
    }
    return this.hfTokenizer;
  }

  /**
   * Encode text using the HuggingFace tokenizer.
   */
  encode(text: string, options: { addSpecialTokens?: boolean } = {}): EncodedInput {
    const tokenizer = this.getHFTokenizer();
    const { addSpecialTokens = true } = options;

    // Use encode() method which returns number[]
    const inputIds = tokenizer.encode(text, { add_special_tokens: addSpecialTokens });

    // Create attention mask (all 1s for now)
    const attentionMask = new Array(inputIds.length).fill(1);

    // Get tokens for debugging/analysis using tokenize method
    const tokens = tokenizer.tokenize(text, { add_special_tokens: addSpecialTokens });

    return {
      inputIds: inputIds.map((id: number) => BigInt(id)),
      attentionMask: attentionMask.map((id: number) => BigInt(id)),
      tokens: tokens,
    };
  }

  /**
   * Encode a list of tokens (not raw text).
   */
  encodeTokens(tokens: string[], options: { addSpecialTokens?: boolean } = {}): EncodedInput {
    const { addSpecialTokens = true } = options;

    // Join tokens with spaces and encode
    // This is a simplified approach - for full accuracy, we'd need token-level encoding
    const text = tokens.join(' ');
    return this.encode(text, { addSpecialTokens });
  }

  /**
   * Run encoder forward pass.
   */
  async runEncoder(
    inputIds: bigint[],
    attentionMask: bigint[]
  ): Promise<InferenceResult> {
    if (!this.session) {
      throw new Error('Model not loaded. Call load() first.');
    }

    const seqLen = inputIds.length;

    // Create tensors - ONNX Runtime requires typed arrays
    const inputIdsTyped = new BigInt64Array(inputIds);
    const attentionMaskTyped = new BigInt64Array(attentionMask);

    const inputIdsTensor = new ort.Tensor('int64', inputIdsTyped, [1, seqLen]);
    const attentionMaskTensor = new ort.Tensor('int64', attentionMaskTyped, [
      1,
      seqLen,
    ]);

    // Run inference
    const results = await this.session.run({
      input_ids: inputIdsTensor,
      attention_mask: attentionMaskTensor,
    });

    // Extract output
    const output = results['last_hidden_state'];
    if (!output) {
      throw new Error('Model did not return last_hidden_state');
    }

    return {
      lastHiddenState: output.data as Float32Array,
      shape: output.dims as number[],
    };
  }

  /**
   * Full inference: encode text and run model.
   */
  async infer(text: string): Promise<InferenceResult> {
    const encoded = this.encode(text);
    return this.runEncoder(encoded.inputIds, encoded.attentionMask);
  }

  /**
   * Check if model is loaded.
   */
  isLoaded(): boolean {
    return this.session !== null;
  }

  /**
   * Check if tokenizer is loaded.
   */
  isTokenizerLoaded(): boolean {
    return this.hfTokenizer !== null;
  }

  /**
   * Get model configuration.
   */
  getConfig(): ModelConfig {
    return { ...this.config };
  }

  /**
   * Update model configuration.
   */
  setConfig(config: Partial<ModelConfig>): void {
    if (config.maxWidth !== undefined) {
      this.config.maxWidth = config.maxWidth;
    }
    if (config.hiddenSize !== undefined) {
      this.config.hiddenSize = config.hiddenSize;
    }
  }

  /**
   * Close the session and release resources.
   */
  async close(): Promise<void> {
    if (this.session) {
      // onnxruntime-node doesn't have explicit close, session is garbage collected
      this.session = null;
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Simple Tokenizer (kept for backwards compatibility, but prefer HF tokenizer)
// ─────────────────────────────────────────────────────────────────────────────

interface TokenizerConfig {
  model: {
    vocab: Record<string, number>;
  };
  added_tokens?: Array<{
    id: number;
    content: string;
    special: boolean;
  }>;
}

/**
 * Simple tokenizer that handles vocab lookup and special tokens.
 * @deprecated Use ModelRunner.getHFTokenizer() instead for proper tokenization.
 */
export class Tokenizer {
  private vocab: Map<string, number>;
  private reverseVocab: Map<number, string>;
  private specialTokens: Set<string>;

  // Standard BERT-style tokens
  private padTokenId: number;
  private unkTokenId: number;
  private clsTokenId: number;
  private sepTokenId: number;

  constructor(config: TokenizerConfig) {
    this.vocab = new Map(Object.entries(config.model.vocab));
    this.reverseVocab = new Map(
      Object.entries(config.model.vocab).map(([k, v]) => [v, k])
    );
    this.specialTokens = new Set();

    // Add special tokens
    if (config.added_tokens) {
      for (const token of config.added_tokens) {
        this.vocab.set(token.content, token.id);
        this.reverseVocab.set(token.id, token.content);
        if (token.special) {
          this.specialTokens.add(token.content);
        }
      }
    }

    // Get standard token IDs
    this.padTokenId = this.vocab.get('[PAD]') ?? 0;
    this.unkTokenId = this.vocab.get('[UNK]') ?? 100;
    this.clsTokenId = this.vocab.get('[CLS]') ?? 101;
    this.sepTokenId = this.vocab.get('[SEP]') ?? 102;
  }

  /**
   * Encode tokens to IDs.
   */
  encode(tokens: string[]): number[] {
    return tokens.map((token) => this.vocab.get(token) ?? this.unkTokenId);
  }

  /**
   * Decode IDs to tokens.
   */
  decode(ids: number[]): string[] {
    return ids.map((id) => this.reverseVocab.get(id) ?? '[UNK]');
  }

  /**
   * Get token ID for a specific token.
   */
  getTokenId(token: string): number | undefined {
    return this.vocab.get(token);
  }

  /**
   * Check if a token is a special token.
   */
  isSpecialToken(token: string): boolean {
    return this.specialTokens.has(token);
  }

  /**
   * Get vocabulary size.
   */
  get vocabSize(): number {
    return this.vocab.size;
  }

  /**
   * Standard token IDs.
   */
  get padId(): number {
    return this.padTokenId;
  }

  get unkId(): number {
    return this.unkTokenId;
  }

  get clsId(): number {
    return this.clsTokenId;
  }

  get sepId(): number {
    return this.sepTokenId;
  }
}
