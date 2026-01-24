from config.relations import CHEMICAL_RELATIONS
from core.state import CheEntity


# class RelationValidator:
#     @staticmethod
#     def is_valid_relation(relation: str) -> bool:
#         return relation in CHEMICAL_RELATIONS

#     @staticmethod
#     def validate_entities(entity1: CheEntity, entity2: CheEntity) -> bool:
#         return bool(entity1.entity.strip() and entity2.entity.strip())

#     @staticmethod
#     def validate_text(text: str) -> bool:
#         return bool(text.strip() and len(text) >= 10)

#     @staticmethod
#     def validate_complexity(complexity: str) -> str:
#         valid_complexities = ["simple", "medium", "complex"]
#         return complexity if complexity in valid_complexities else valid_complexities[1]

class RelationValidator:
    @staticmethod
    def is_valid_relation(relation: str) -> bool:
        # Check if it's Chinese relation
        if relation in CHEMICAL_RELATIONS:
            return True
        
        # Map common English names to Chinese
        english_to_chinese = {
            "chemical reaction": "反应与转化",
            "reaction": "反应与转化",
            "reaction and transformation": "反应与转化",
            "composition": "组成与结构",
            "structure": "组成与结构",
            "property": "属性",
            "attribute": "属性",
            "others": "其他",
            "common component": "共同组成物",
            "contains": "包含",
            "contains relationship": "包含",
        }
        
        if relation.lower() in english_to_chinese:
            return True
            
        return False

    @staticmethod
    def normalize_relation(relation: str) -> str:
        """Convert English relation names to Chinese"""
        english_to_chinese = {
            "chemical reaction": "反应与转化",
            "reaction": "反应与转化",
            "reaction and transformation": "反应与转化",
            "reaction & transformation": "反应与转化",
            "composition": "组成与结构",
            "structure": "组成与结构",
            "property": "属性",
            "attribute": "属性",
            "others": "其他",
            "other": "其他",
            "common component": "共同组成物",
            "common constituent": "共同组成物",
            "contains": "包含",
            "contains relationship": "包含",
        }
        
        # Try exact match first
        if relation in CHEMICAL_RELATIONS:
            return relation
            
        # Try case-insensitive match
        lower_relation = relation.lower()
        if lower_relation in english_to_chinese:
            return english_to_chinese[lower_relation]
            
        # Return original if no match
        return relation