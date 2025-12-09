import { describe, it, expect } from 'vitest';
import { tokenize, tokenizeText } from '../src/tokenizer.js';

describe('tokenizer', () => {
  describe('tokenize', () => {
    it('should tokenize simple text', () => {
      const tokens = tokenize('Hello world');
      expect(tokens).toHaveLength(2);
      expect(tokens[0].text).toBe('hello');
      expect(tokens[1].text).toBe('world');
    });

    it('should preserve positions', () => {
      const tokens = tokenize('Hello world');
      expect(tokens[0].start).toBe(0);
      expect(tokens[0].end).toBe(5);
      expect(tokens[1].start).toBe(6);
      expect(tokens[1].end).toBe(11);
    });

    it('should handle URLs as single tokens', () => {
      const tokens = tokenize('Visit https://example.com today');
      expect(tokens).toHaveLength(3);
      expect(tokens[1].text).toBe('https://example.com');
    });

    it('should handle emails as single tokens', () => {
      const tokens = tokenize('Email user@example.com now');
      expect(tokens).toHaveLength(3);
      expect(tokens[1].text).toBe('user@example.com');
    });

    it('should handle @ handles', () => {
      const tokens = tokenize('Follow @johndoe on Twitter');
      expect(tokens).toHaveLength(4);
      expect(tokens[1].text).toBe('@johndoe');
    });

    it('should handle hyphenated words', () => {
      const tokens = tokenize('state-of-the-art technology');
      expect(tokens).toHaveLength(2);
      expect(tokens[0].text).toBe('state-of-the-art');
    });

    it('should handle punctuation as separate tokens', () => {
      const tokens = tokenize('Hello, world!');
      expect(tokens).toHaveLength(4);
      expect(tokens[1].text).toBe(',');
      expect(tokens[3].text).toBe('!');
    });

    it('should preserve case when lower=false', () => {
      const tokens = tokenize('Hello World', false);
      expect(tokens[0].text).toBe('Hello');
      expect(tokens[1].text).toBe('World');
    });
  });

  describe('tokenizeText', () => {
    it('should return only token strings', () => {
      const tokens = tokenizeText('Hello world');
      expect(tokens).toEqual(['hello', 'world']);
    });
  });
});
