import json
import random
from core.agent import ChemicalRelationAgent
from config.relations import rl


def main():
    agent = ChemicalRelationAgent()

    rd = {}
    with (
        open("enChemRE/output_001_10001_15000 (5000)_qiyi.json", "r", encoding="utf-8") as f,
        open("data/relations.txt", "r", encoding="utf-8") as r,
    ):
        d = json.load(f)
        for line in r:
            x = line.strip().split("=")
            rd[int(x[0])] = x[1]

    relation = []
    data = {}
    while not relation:
        idx = random.randint(0, len(d) - 1)
        data = d[idx]
        relation = json.loads(d[idx]["relations"])

    from_id = relation[0]["fromId"]
    to_id = relation[0]["toId"]
    label_id = relation[0]["labelId"]
    entities = json.loads(data["entities"])

    entity1 = entity2 = None
    for entity in entities:
        if entity["id"] == from_id:
            entity1 = entity
        if entity["id"] == to_id:
            entity2 = entity

    if entity1 is None or entity2 is None:
        print("error")
        return

    test_case = {
        "text": data["content"],
        "entity1": entity1["text"],
        "entity1_start": entity1["startOffset"],
        "entity1_end": entity1["endOffset"],
        "entity2": entity2["text"],
        "entity2_start": entity2["startOffset"],
        "entity2_end": entity2["endOffset"],
    }

    result = agent.process(
        test_case["text"],
        test_case["entity1"],
        test_case["entity1_start"],
        test_case["entity1_end"],
        test_case["entity2"],
        test_case["entity2_start"],
        test_case["entity2_end"],
    )

    print()
    print("===== 结果")
    print(f"输入文本：{test_case['text']}")
    print(f"实体对：{test_case['entity1']} - {test_case['entity2']}")
    print(f"识别关系：{result.final_relation}")
    print(f"目标关系：{rl.get_top(rd[label_id])} - {rd[label_id]}")
    print(f"置信度：{result.confidence}")
    print(f"候选关系：{result.relation_candidates}")
    # print()
    # for idx, step in enumerate(result.reasoning_steps):
    #     print(f"  {idx+1} {step}")


if __name__ == "__main__":
    main()
