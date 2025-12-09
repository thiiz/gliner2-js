/**
 * Schema builder for defining extraction tasks.
 * Provides a fluent API for constructing extraction schemas.
 *
 * Ported from engine.py Schema and StructureBuilder classes.
 */

export type FieldDType = 'str' | 'list';

export interface FieldConfig {
  dtype: FieldDType;
  description?: string;
  choices?: string[];
  threshold?: number;
}

export interface ClassificationConfig {
  task: string;
  labels: string[];
  multi_label: boolean;
  cls_threshold: number;
  true_label: string[];
  label_descriptions?: Record<string, string>;
}

export interface SchemaDict {
  json_structures: Array<Record<string, Record<string, string>>>;
  json_descriptions: Record<string, Record<string, string>>;
  classifications: ClassificationConfig[];
  entities: Record<string, string>;
  entity_descriptions: Record<string, string>;
  relations: Array<Record<string, { head: string; tail: string }>>;
  relation_descriptions?: Record<string, string>;
}

export interface FieldMetadata {
  dtype: FieldDType;
  threshold?: number;
  choices?: string[];
}

// ─────────────────────────────────────────────────────────────────────────────
// StructureBuilder
// ─────────────────────────────────────────────────────────────────────────────

export class StructureBuilder {
  private schema: Schema;
  private parent: string;
  private fields: Record<string, string> = {};
  private fieldOrder: string[] = [];
  private descriptions: Record<string, string> = {};
  private finished = false;

  constructor(schema: Schema, parent: string) {
    this.schema = schema;
    this.parent = parent;
  }

  /**
   * Add a field to the structured data.
   */
  field(
    name: string,
    options: {
      dtype?: FieldDType;
      description?: string;
      choices?: string[];
      threshold?: number;
    } = {}
  ): StructureBuilder {
    const { dtype = 'list', description, choices, threshold } = options;

    this.fields[name] = '';
    this.fieldOrder.push(name);

    // Store metadata in parent schema
    const key = `${this.parent}.${name}`;
    this.schema._fieldMetadata[key] = {
      dtype,
      threshold,
      choices,
    };

    if (description) {
      this.descriptions[name] = description;
    }

    return this;
  }

  /**
   * Auto-finish this structure when needed.
   */
  _autoFinish(): void {
    if (this.finished) return;
    this.finished = true;

    if (Object.keys(this.fields).length > 0) {
      this.schema._schemaDict.json_structures.push({
        [this.parent]: this.fields,
      });

      if (Object.keys(this.descriptions).length > 0) {
        this.schema._schemaDict.json_descriptions[this.parent] =
          this.descriptions;
      }

      this.schema._fieldOrders[this.parent] = this.fieldOrder;
    }
  }

  // Proxy methods to auto-finish and delegate to Schema
  entities(
    entityTypes: string | string[] | Record<string, string | FieldConfig>,
    options?: { dtype?: FieldDType; threshold?: number }
  ): Schema {
    this._autoFinish();
    return this.schema.entities(entityTypes, options);
  }

  classification(
    task: string,
    labels: string[] | Record<string, string>,
    options?: { multi_label?: boolean; cls_threshold?: number }
  ): Schema {
    this._autoFinish();
    return this.schema.classification(task, labels, options);
  }

  relations(
    relationTypes: string | string[] | Record<string, string>,
    options?: { threshold?: number }
  ): Schema {
    this._autoFinish();
    return this.schema.relations(relationTypes, options);
  }

  structure(name: string): StructureBuilder {
    this._autoFinish();
    return this.schema.structure(name);
  }

  build(): SchemaDict {
    this._autoFinish();
    return this.schema.build();
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Schema
// ─────────────────────────────────────────────────────────────────────────────

export class Schema {
  _schemaDict: SchemaDict = {
    json_structures: [],
    json_descriptions: {},
    classifications: [],
    entities: {},
    entity_descriptions: {},
    relations: [],
  };

  _fieldMetadata: Record<string, FieldMetadata> = {};
  _entityMetadata: Record<string, { dtype: FieldDType; threshold?: number }> =
    {};
  _relationMetadata: Record<string, { threshold?: number }> = {};
  _fieldOrders: Record<string, string[]> = {};
  _entityOrder: string[] = [];
  _relationOrder: string[] = [];

  private _activeStructureBuilder: StructureBuilder | null = null;

  /**
   * Start building a structured data schema for hierarchical extraction.
   */
  structure(name: string): StructureBuilder {
    if (this._activeStructureBuilder) {
      this._activeStructureBuilder._autoFinish();
    }
    this._activeStructureBuilder = new StructureBuilder(this, name);
    return this._activeStructureBuilder;
  }

  /**
   * Add a text classification task.
   */
  classification(
    task: string,
    labels: string[] | Record<string, string>,
    options: { multi_label?: boolean; cls_threshold?: number } = {}
  ): Schema {
    if (this._activeStructureBuilder) {
      this._activeStructureBuilder._autoFinish();
      this._activeStructureBuilder = null;
    }

    const { multi_label = false, cls_threshold = 0.5 } = options;

    let labelNames: string[];
    let labelDescriptions: Record<string, string> | undefined;

    if (Array.isArray(labels)) {
      labelNames = labels;
    } else {
      labelNames = Object.keys(labels);
      labelDescriptions = labels;
    }

    const config: ClassificationConfig = {
      task,
      labels: labelNames,
      multi_label,
      cls_threshold,
      true_label: ['N/A'],
    };

    if (labelDescriptions) {
      config.label_descriptions = labelDescriptions;
    }

    this._schemaDict.classifications.push(config);
    return this;
  }

  /**
   * Add entity extraction task for named entity recognition.
   */
  entities(
    entityTypes: string | string[] | Record<string, string | FieldConfig>,
    options: { dtype?: FieldDType; threshold?: number } = {}
  ): Schema {
    if (this._activeStructureBuilder) {
      this._activeStructureBuilder._autoFinish();
      this._activeStructureBuilder = null;
    }

    const { dtype = 'list', threshold } = options;
    const entities = this._parseEntityInput(entityTypes);

    for (const [entityName, config] of Object.entries(entities)) {
      this._schemaDict.entities[entityName] = '';

      if (!this._entityOrder.includes(entityName)) {
        this._entityOrder.push(entityName);
      }

      const entityDtype = config.dtype ?? dtype;
      const entityThreshold = config.threshold ?? threshold;

      this._entityMetadata[entityName] = {
        dtype: entityDtype,
        threshold: entityThreshold,
      };

      if (config.description) {
        this._schemaDict.entity_descriptions[entityName] = config.description;
      }
    }

    return this;
  }

  /**
   * Add relation extraction task.
   */
  relations(
    relationTypes: string | string[] | Record<string, string>,
    options: { threshold?: number } = {}
  ): Schema {
    if (this._activeStructureBuilder) {
      this._activeStructureBuilder._autoFinish();
      this._activeStructureBuilder = null;
    }

    const { threshold } = options;
    let relations: Record<string, { description?: string }>;

    if (typeof relationTypes === 'string') {
      relations = { [relationTypes]: {} };
    } else if (Array.isArray(relationTypes)) {
      relations = Object.fromEntries(relationTypes.map((r) => [r, {}]));
    } else {
      relations = Object.fromEntries(
        Object.entries(relationTypes).map(([name, desc]) => [
          name,
          { description: desc },
        ])
      );
    }

    for (const [relationName, config] of Object.entries(relations)) {
      this._schemaDict.relations.push({
        [relationName]: { head: '', tail: '' },
      });

      if (!this._relationOrder.includes(relationName)) {
        this._relationOrder.push(relationName);
      }

      this._fieldOrders[relationName] = ['head', 'tail'];
      this._relationMetadata[relationName] = { threshold };

      if (config.description) {
        if (!this._schemaDict.relation_descriptions) {
          this._schemaDict.relation_descriptions = {};
        }
        this._schemaDict.relation_descriptions[relationName] =
          config.description;
      }
    }

    return this;
  }

  /**
   * Build the final schema dictionary.
   */
  build(): SchemaDict {
    if (this._activeStructureBuilder) {
      this._activeStructureBuilder._autoFinish();
      this._activeStructureBuilder = null;
    }
    return this._schemaDict;
  }

  private _parseEntityInput(
    entityTypes: string | string[] | Record<string, string | FieldConfig>
  ): Record<string, Partial<FieldConfig>> {
    if (typeof entityTypes === 'string') {
      return { [entityTypes]: {} };
    } else if (Array.isArray(entityTypes)) {
      return Object.fromEntries(entityTypes.map((name) => [name, {}]));
    } else {
      const result: Record<string, Partial<FieldConfig>> = {};
      for (const [name, config] of Object.entries(entityTypes)) {
        if (typeof config === 'string') {
          result[name] = { description: config };
        } else {
          result[name] = config;
        }
      }
      return result;
    }
  }
}

/**
 * Create a new schema for defining extraction tasks.
 */
export function createSchema(): Schema {
  return new Schema();
}
