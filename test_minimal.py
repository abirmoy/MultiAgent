import json
import traceback

print("=== MINIMAL TEST ===")

# 1. Try to load the file
try:
    filepath = "enChemRE/output_001_10001_15000 (5000)_qiyi.json"
    print(f"Loading: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"✓ Loaded {len(data)} samples")
    print(f"First sample keys: {list(data[0].keys())}")
except Exception as e:
    print(f"✗ Error loading file: {e}")
    print(traceback.format_exc())

# 2. Try to create agent
print("\nTrying to create agent...")
try:
    from core.agent import ChemicalRelationAgent
    agent = ChemicalRelationAgent(use_multi_agent=True)
    print("✓ Agent created successfully")
except Exception as e:
    print(f"✗ Error creating agent: {e}")
    print(traceback.format_exc())

print("\n=== END TEST ===")
