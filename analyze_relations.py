import json
import os
import glob
from collections import defaultdict

def analyze_relations():
    data_dir = "enChemRE"
    label_examples = defaultdict(list)
    
    # Get all JSON files
    json_files = glob.glob(os.path.join(data_dir, "*.json"))
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for item in data:
                label_id = item.get('labelId')
                if label_id:
                    example = {
                        'entity1': item.get('entity1', ''),
                        'entity2': item.get('entity2', ''),
                        'text': item.get('text', '')[:150] + "...",
                        'file': os.path.basename(json_file)
                    }
                    label_examples[label_id].append(example)
                    
        except Exception as e:
            print(f"Error processing {json_file}: {e}")
    
    # Print examples for each labelId
    for label_id in range(1, 52):
        print(f"\n=== LabelId: {label_id} ===")
        examples = label_examples.get(label_id, [])
        
        if examples:
            # Show first 2 examples
            for i, ex in enumerate(examples[:2]):
                print(f"Example {i+1}:")
                print(f"  Entities: {ex['entity1']} -> {ex['entity2']}")
                print(f"  Text: {ex['text']}")
                print(f"  File: {ex['file']}")
        else:
            print("No examples found")
    
    # Summary
    print(f"\n=== SUMMARY ===")
    print(f"Total labelIds with examples: {len(label_examples)}")
    for label_id in sorted(label_examples.keys()):
        print(f"LabelId {label_id}: {len(label_examples[label_id])} examples")

if __name__ == "__main__":
    analyze_relations()
