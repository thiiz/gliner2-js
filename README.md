⚠️ Limitações Atuais:
A precisão não é ideal porque o modelo ONNX exportado contém apenas o encoder, não o span FFN (feedforward network) que é essencial para a arquitetura GLiNER. O span FFN transforma as representações de span antes do scoring.

🚀 Para melhorar a precisão:
Exportar o modelo completo: Modificar 
export_onnx.py
 para incluir:
span_rep_layer (FFN para representação de spans)
entity_type_proj (projeção de tipos de entidade)
Implementar o head completo em TypeScript: Após exportar essas camadas, implementar a lógica correta de span scoring.
📊 Resultados atuais:
Texto	Entidades Detectadas
"Apple CEO Tim Cook announced iPhone 15 in Cupertino."	company: "Apple CEO", person: "Cook", "Tim", product: "iPhone", "15", location: "Cupertino"
"O presidente Lula visitou São Paulo..."	pessoa: "Lula", "CEO", organização: "Petrobras"
📝 Como usar:
typescript
import { GLiNER2 } from 'gliner2-js';

const extractor = await GLiNER2.fromPretrained('./models');

const result = await extractor.extractEntities(
  'Apple CEO Tim Cook announced iPhone 15 in Cupertino.',
  ['company', 'person', 'product', 'location']
);

console.log(result.entities);