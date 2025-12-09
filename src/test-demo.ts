/**
 * Test script for GLiNER2 library.
 * 
 * Run with: bun run test:demo
 */

import { GLiNER2 } from './index.js';
import * as path from 'node:path';

const MODELS_DIR = path.join(import.meta.dirname, '..', 'models');

async function main() {
  console.log('🚀 GLiNER2 Test Script\n');
  console.log('Loading model from:', MODELS_DIR);

  const startLoad = Date.now();
  const extractor = await GLiNER2.fromPretrained(MODELS_DIR);
  console.log(`✅ Model loaded in ${Date.now() - startLoad}ms\n`);

  // Test 1: Basic Entity Extraction
  console.log('━'.repeat(60));
  console.log('Test 1: Basic Entity Extraction');
  console.log('━'.repeat(60));

  const text1 = 'Apple CEO Tim Cook announced iPhone 15 in Cupertino.';
  console.log(`Text: "${text1}"`);
  console.log('Entity types: company, person, product, location\n');

  const startInference = Date.now();
  const result1 = await extractor.extractEntities(
    text1,
    ['company', 'person', 'product', 'location']
  );
  console.log(`Inference time: ${Date.now() - startInference}ms`);
  console.log('Result:', JSON.stringify(result1, null, 2));

  // Test 2: Portuguese Text
  console.log('\n' + '━'.repeat(60));
  console.log('Test 2: Portuguese Text');
  console.log('━'.repeat(60));

  const text2 = 'O presidente Lula visitou São Paulo na semana passada para encontrar o CEO da Petrobras.';
  console.log(`Text: "${text2}"`);
  console.log('Entity types: pessoa, local, organização\n');

  const result2 = await extractor.extractEntities(
    text2,
    ['pessoa', 'local', 'organização'],
    { threshold: 0.3 }
  );
  console.log('Result:', JSON.stringify(result2, null, 2));

  // Test 3: With Entity Descriptions
  console.log('\n' + '━'.repeat(60));
  console.log('Test 3: With Entity Descriptions');
  console.log('━'.repeat(60));

  const text3 = 'Microsoft bought Activision for $68 billion in 2023.';
  console.log(`Text: "${text3}"`);
  console.log('Entity types with descriptions...\n');

  const result3 = await extractor.extractEntities(
    text3,
    {
      'acquiring_company': 'The company making the acquisition',
      'acquired_company': 'The company being acquired',
      'amount': 'The acquisition price or value',
      'year': 'The year of the acquisition'
    },
    { threshold: 0.3 }
  );
  console.log('Result:', JSON.stringify(result3, null, 2));

  // Test 4: Classification (if model supports it)
  console.log('\n' + '━'.repeat(60));
  console.log('Test 4: Text Classification');
  console.log('━'.repeat(60));

  const text4 = 'This product is amazing! I love it so much.';
  console.log(`Text: "${text4}"`);
  console.log('Task: sentiment [positive, negative, neutral]\n');

  try {
    const result4 = await extractor.classifyText(
      text4,
      { sentiment: ['positive', 'negative', 'neutral'] },
      { threshold: 0.3 }
    );
    console.log('Result:', JSON.stringify(result4, null, 2));
  } catch (error) {
    console.log('Classification not supported or error:', (error as Error).message);
  }

  // Test 5: Lower threshold for more results
  console.log('\n' + '━'.repeat(60));
  console.log('Test 5: Lower Threshold (0.1)');
  console.log('━'.repeat(60));

  const result5 = await extractor.extractEntities(
    text1,
    ['company', 'person', 'product', 'location'],
    { threshold: 0.1 }
  );
  console.log('Result:', JSON.stringify(result5, null, 2));

  // Cleanup
  await extractor.close();
  console.log('\n✅ All tests completed!');
}

main().catch(console.error);
