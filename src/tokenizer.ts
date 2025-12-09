/**
 * Whitespace-based tokenizer that treats:
 * - URLs → single token
 * - Emails → single token
 * - @handles → single token
 * - Words with optional -/_ inside → single token
 * - Any other non-space char → single token
 *
 * Ported from processor.py WhitespaceTokenSplitter
 */

export interface Token {
  text: string;
  start: number;
  end: number;
}

// Pre-compiled regex pattern matching Python version
const TOKEN_PATTERN =
  /(?:https?:\/\/[^\s]+|www\.[^\s]+)|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|@[a-z0-9_]+|\w+(?:[-_]\w+)*|\S/gi;

/**
 * Tokenize text into word/punctuation tokens with character offsets.
 *
 * @param text - Input text to tokenize
 * @param lower - Whether to lowercase the text (default: true)
 * @returns Array of tokens with text and character positions
 */
export function tokenize(text: string, lower = true): Token[] {
  const processedText = lower ? text.toLowerCase() : text;
  const tokens: Token[] = [];

  // Reset lastIndex for global regex
  TOKEN_PATTERN.lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = TOKEN_PATTERN.exec(processedText)) !== null) {
    tokens.push({
      text: match[0],
      start: match.index,
      end: match.index + match[0].length,
    });
  }

  return tokens;
}

/**
 * Simple tokenize that returns only token strings (no positions).
 */
export function tokenizeText(text: string, lower = true): string[] {
  return tokenize(text, lower).map((t) => t.text);
}
