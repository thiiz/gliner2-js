/**
 * ONNX Model Inference - loads and runs the GLiNER2 model.
 *
 * This module wraps onnxruntime-node for efficient inference.
 */

import * as ort from 'onnxruntime-node';
import * as fs from 'node:fs';

export interface ModelConfig {
  maxWidth: number;
  hiddenSize: number;
}

export interface InferenceResult {
  lastHiddenState: Float32Array;
  shape: number[];
}

/**
 * ONNX Model Runner for GLiNER2.
 */
export class ModelRunner {
  private session: ort.InferenceSession | null = null;
  private config: ModelConfig;
  private tokenizer: Tokenizer | null = null;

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
   * Load tokenizer from tokenizer.json file.
   */
  async loadTokenizer(tokenizerPath: string): Promise<void> {
    if (!fs.existsSync(tokenizerPath)) {
      throw new Error(`Tokenizer file not found: ${tokenizerPath}`);
    }

    const tokenizerJson = JSON.parse(fs.readFileSync(tokenizerPath, 'utf-8'));
    this.tokenizer = new Tokenizer(tokenizerJson);
  }

  /**
   * Get the loaded tokenizer.
   */
  getTokenizer(): Tokenizer {
    if (!this.tokenizer) {
      throw new Error('Tokenizer not loaded. Call loadTokenizer() first.');
    }
    return this.tokenizer;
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

    // Create tensors
    const inputIdsTensor = new ort.Tensor('int64', inputIds, [1, seqLen]);
    const attentionMaskTensor = new ort.Tensor('int64', attentionMask, [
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
   * Check if model is loaded.
   */
  isLoaded(): boolean {
    return this.session !== null;
  }

  /**
   * Get model configuration.
   */
  getConfig(): ModelConfig {
    return { ...this.config };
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
// Simple Tokenizer (based on tokenizer.json format)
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
