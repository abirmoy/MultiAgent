import json
from core.agent import ChemicalRelationAgent

# Load data
with open('enChemRE/output_001_10001_15000 (5000)_qiyi.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Take first sample
sample = data[0]
print(f"Sample ID: {sample['id']}")
print(f"Text: {sample['text'][:200]}...")
print(f"Entity1: {sample['entity1']} at {sample['from_offset']}")
print(f"Entity2: {sample['entity2']} at {sample['to_offset']}")

# Create agent (single mode first)
print("\nCreating agent in SINGLE mode...")
agent = ChemicalRelationAgent(use_multi_agent=False)

# Process
result = agent.process(
    text=sample['text'],
    entity1=sample['entity1'],
    entity1_start=sample['from_offset'],
    entity1_end=sample['from_offset'] + len(sample['entity1']),
    entity2=sample['entity2'],
    entity2_start=sample['to_offset'],
    entity2_end=sample['to_offset'] + len(sample['entity2'])
)

print(f"\nResult:")
print(f"Predicted: {result.final_relation}")
print(f"Confidence: {result.confidence}")
print(f"Candidates: {result.relation_candidates}")