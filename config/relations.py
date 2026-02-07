# ./config/relations.py - UPDATED TO USE relations-des.txt
from typing import List, Dict

CHEMICAL_RELATIONS = [
    "包含",
    "组成与结构",
    "属性",
    "反应与转化",
    "其他",
    "共同组成物",
]

levels = {
    "1": "包含",
    "2": "组成与结构",
    "3": "属性",
    "4": "反应与转化",
    "5": "其他",
    "6": "共同组成物"
}

class RelationLevel:
    def __init__(self) -> None:
        self.lookup = {}
        self.rd = {}  # labelId -> specific relation
        self.specific_to_id = {}  # specific relation -> labelId
        self.top_level_map = {}  # specific relation -> top level
        
        with open("data/relations-des.txt", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                    
                arr = line.split("=")
                if len(arr) < 3:
                    continue
                    
                label_id = int(arr[0])
                relation_name = arr[1]
                
                # Extract level from third part (e.g., "4.1，如果entity1...")
                level_part = arr[2]
                # Get the part before Chinese comma if exists
                if '，' in level_part:
                    level_code = level_part.split('，')[0]
                else:
                    level_code = level_part
                
                # Get top level (first part before dot)
                top_level_code = level_code.split(".")[0]
                top_level = levels.get(top_level_code, "其他")
                
                self.lookup[relation_name] = top_level
                self.rd[label_id] = relation_name
                self.specific_to_id[relation_name] = label_id
                self.top_level_map[relation_name] = top_level
        
        print(f"[RelationLevel] Loaded {len(self.rd)} relations from relations-des.txt")

    def get_top(self, key: str) -> str:
        return self.lookup.get(key, "未知")
    
    def get_relation(self, label_id: int) -> str:
        return self.rd.get(label_id, "未知关系")
    
    def get_label_id(self, relation_name: str) -> int:
        return self.specific_to_id.get(relation_name, -1)
    
    def get_all_label_ids(self) -> List[int]:
        return list(self.rd.keys())
    
    def get_relations_by_top_level(self, top_level: str) -> Dict[int, str]:
        """Get all relations belonging to a top-level category"""
        result = {}
        for label_id, relation_name in self.rd.items():
            if self.get_top(relation_name) == top_level:
                result[label_id] = relation_name
        return result
    
    def is_valid_label_id(self, label_id: int) -> bool:
        """Check if labelId is valid (1-51)"""
        return 1 <= label_id <= 51 and label_id in self.rd
    
    def validate_relation_pair(self, relation_name: str, label_id: int) -> bool:
        """Check if relation name matches labelId"""
        expected_name = self.get_relation(label_id)
        return expected_name == relation_name and expected_name != "未知关系"


rl = RelationLevel()