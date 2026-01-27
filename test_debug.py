import os
import sys

print("=== DEBUG SCRIPT ===")

# 1. Check if file exists
file_path = "enChemRE/output_001_10001_15000.json"
print(f"1. Checking file: {file_path}")
if os.path.exists(file_path):
    print(f"   ✓ File exists ({os.path.getsize(file_path)} bytes)")
else:
    print(f"   ✗ File NOT FOUND")
    print(f"   Current directory: {os.getcwd()}")
    print(f"   Available files in enChemRE/:")
    if os.path.exists("enChemRE"):
        for f in os.listdir("enChemRE"):
            print(f"     - {f}")

# 2. Try to import the agent
print("\n2. Testing imports...")
try:
    from core.agent import ChemicalRelationAgent
    print("   ✓ Imported ChemicalRelationAgent")
except ImportError as e:
    print(f"   ✗ Import error: {e}")

# 3. Check agents directory
print("\n3. Checking agents directory...")
if os.path.exists("agents"):
    print(f"   ✓ agents/ directory exists")
    print(f"   Contents: {os.listdir('agents')}")
else:
    print(f"   ✗ agents/ directory NOT FOUND")

print("\n=== END DEBUG ===")