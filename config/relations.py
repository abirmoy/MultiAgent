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
        self.rd = {}
        with open("data/relations.txt", "r", encoding="utf-8") as f:
            for line in f:
                arr = line.strip().split("=")
                if len(arr) != 3:
                    continue
                level = arr[2].split(".")[0]
                self.lookup[arr[1]] = levels[level]
                self.rd[int(arr[0])] = arr[1]

    def get_top(self, key: str) -> str:
        return self.lookup.get(key, "未知")
    
    def get_relation(self, key: int) -> str:
        return self.rd.get(key, "")


rl = RelationLevel()