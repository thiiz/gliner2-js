import { describe, it, expect } from 'vitest';
import { createSchema } from '../src/schema.js';

describe('schema', () => {
  describe('createSchema', () => {
    it('should create an empty schema', () => {
      const schema = createSchema();
      const built = schema.build();
      expect(built.entities).toEqual({});
      expect(built.classifications).toEqual([]);
      expect(built.json_structures).toEqual([]);
      expect(built.relations).toEqual([]);
    });
  });

  describe('entities', () => {
    it('should add entity types from array', () => {
      const schema = createSchema().entities(['person', 'location']);
      const built = schema.build();
      expect(Object.keys(built.entities)).toEqual(['person', 'location']);
    });

    it('should add entity types with descriptions', () => {
      const schema = createSchema().entities({
        person: 'A human being',
        location: 'A geographical place',
      });
      const built = schema.build();
      expect(built.entity_descriptions['person']).toBe('A human being');
      expect(built.entity_descriptions['location']).toBe('A geographical place');
    });
  });

  describe('classification', () => {
    it('should add classification task', () => {
      const schema = createSchema().classification('sentiment', [
        'positive',
        'negative',
        'neutral',
      ]);
      const built = schema.build();
      expect(built.classifications).toHaveLength(1);
      expect(built.classifications[0].task).toBe('sentiment');
      expect(built.classifications[0].labels).toEqual([
        'positive',
        'negative',
        'neutral',
      ]);
    });

    it('should support multi-label classification', () => {
      const schema = createSchema().classification(
        'topics',
        ['tech', 'business', 'sport'],
        { multi_label: true }
      );
      const built = schema.build();
      expect(built.classifications[0].multi_label).toBe(true);
    });
  });

  describe('structure', () => {
    it('should create structured data schema', () => {
      const schema = createSchema()
        .structure('product')
        .field('name', { dtype: 'str' })
        .field('price')
        .build();

      expect(schema.json_structures).toHaveLength(1);
      expect(schema.json_structures[0]).toHaveProperty('product');
    });
  });

  describe('relations', () => {
    it('should add relation types', () => {
      const schema = createSchema().relations(['works_for', 'located_in']);
      const built = schema.build();
      expect(built.relations).toHaveLength(2);
    });
  });

  describe('chaining', () => {
    it('should support method chaining', () => {
      const schema = createSchema()
        .entities(['person'])
        .classification('sentiment', ['positive', 'negative'])
        .relations(['works_for']);

      const built = schema.build();
      expect(Object.keys(built.entities)).toContain('person');
      expect(built.classifications).toHaveLength(1);
      expect(built.relations).toHaveLength(1);
    });
  });
});
