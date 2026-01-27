from typing import List

CHEMICAL_RELATIONS = [
    "包含",
    "组成与结构",
    "属性",
    "反应与转化",
    "共同组成物",
    "其他",
    # "元素组成",
    # "官能团归属",
    # "混合物组分",
    # "中间体",
    # "衍生物",
    # "参照物",
    # "同种物质",
    # "配位体",
    # "同类物质",
    # "同系物",
    # "烷基衍生物",
    # "副产物",
    # "反应生成",
    # "取代反应",
    # "加成反应",
    # "消去反应",
    # "聚合反应",
    # "氧化反应",
    # "还原反应",
    # "酯化反应",
    # "水解反应",
    # "置换反应",
    # "复分解反应",
    # "分解反应",
    # "反应作用",
    # "调控反应进程",
    # "催化作用（催化剂）",
    # "氧化作用（氧化剂）",
    # "还原作用（还原剂）",
    # "抑制作用（抑制剂）",
    # "引发作用（引发剂）",
    # "调节作用（酸碱调节剂等）",
    # "络合作用（络合剂）",
    # "萃取作用（萃取剂）",
    # "干燥作用（干燥剂）",
    # "阻聚作用（阻聚剂）",
    # "副产物生成",
    # "官能团脱除",
    # "影响",
    # "变化（有产物）",
    # "物理变化",
    # "溶解",
    # "共同反应物",
    # "共同产物",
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
        
        with open("data/relations.txt", "r", encoding="utf-8") as f:
            for line in f:
                arr = line.strip().split("=")
                if len(arr) != 3:
                    continue
                label_id = int(arr[0])
                relation_name = arr[1]
                level = arr[2].split(".")[0]
                
                self.lookup[relation_name] = levels[level]
                self.rd[label_id] = relation_name
                self.specific_to_id[relation_name] = label_id

    def get_top(self, key: str) -> str:
        return self.lookup.get(key, "未知")
    
    def get_relation(self, label_id: int) -> str:
        return self.rd.get(label_id, "未知关系")
    
    def get_label_id(self, relation_name: str) -> int:
        return self.specific_to_id.get(relation_name, -1)
    
    def get_all_label_ids(self) -> List[int]:
        return list(self.rd.keys())


rl = RelationLevel()