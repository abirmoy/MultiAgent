import json
import logging
from core.agent import ChemicalRelationAgent
from config.relations import rl

logging.basicConfig(level="INFO", format="%(asctime)s %(message)s")


def main():
    agent = ChemicalRelationAgent()
    llm_data = {}
    rel_data = {}
    right_data = {}

    with open("data/data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    relation = []
    with open("evl.log", "w", encoding="utf-8") as w:
        for d in data:
            relation = json.loads(d["relations"])
            if not relation:
                w.write(f"ignore {d}\n")
                continue

            from_id = relation[0]["fromId"]
            to_id = relation[0]["toId"]
            label_id = relation[0]["labelId"]
            entities = json.loads(d["entities"])

            entity1 = entity2 = None
            for entity in entities:
                if entity["id"] == from_id:
                    entity1 = entity
                if entity["id"] == to_id:
                    entity2 = entity

            if entity1 is None or entity2 is None or entity1 == entity2:
                w.write(f"entity error {d}\n")
                continue

            test_case = {
                "text": d["content"],
                "entity1": entity1["text"],
                "entity1_start": entity1["startOffset"],
                "entity1_end": entity1["endOffset"],
                "entity2": entity2["text"],
                "entity2_start": entity2["startOffset"],
                "entity2_end": entity2["endOffset"],
            }

            try:
                result = agent.process(**test_case)
            except Exception as e:
                logging.error(f"{d} exception: {str(e)}")
                continue

            w.write("===== 结果\n")
            w.write(f"输入文本：{test_case['text']}\n")
            w.write(f"实体对：{test_case['entity1']} - {test_case['entity2']}\n")
            llm = result.final_relation
            if llm in llm_data:
                llm_data[llm] += 1
            else:
                llm_data[llm] = 1
            w.write(f"识别关系：{llm}\n")
            r = rl.get_relation(label_id)
            real = rl.get_top(r)
            if real in rel_data:
                rel_data[real] += 1
            else:
                rel_data[real] = 1
            if llm == real:
                if llm in right_data:
                    right_data[llm] += 1
                else:
                    right_data[llm] = 1
            w.write(f"目标关系：{real} - {r}\n")
            w.write(f"置信度：{result.confidence}\n")
            w.write(f"候选关系：{result.relation_candidates}\n")
            w.write("--"*50 + "\n")
            w.flush()

        w.write(f"llm {llm_data}\n")
        w.write(f"rel {rel_data}\n")
        for k, v in llm_data.items():
            rc = rel_data.get(k, 0)
            r = right_data.get(k, 0)
            acc = r / v
            rec = r / rc if rc != 0 else 0
            w.write(f"{k}: acc {acc:.2f}, rec {rec:.2f}\n")


if __name__ == "__main__":
    main()
