import time
import json
import logging

from nodes.base_node import BaseNode
from core.state import AgentState
from utils.validators import RelationValidator
from utils.text_processor import TextProcessor
# from models.prompt import selection_prompt
from models.prompt_selector import selection_prompt
from typing import List


class RelationSelector(BaseNode):
    def process(self, state: AgentState) -> AgentState:
        start_time = time.time()
        logging.info("\n")
        logging.info("===== 最终选择")

        if not state.relation_candidates:
            state.final_relation = "未知关系"
            state.confidence = 0.0
            return state

        prompt = selection_prompt(state)
        response = self.llm_client.generate_response(prompt, max_tokens=150)

        response = TextProcessor.remove_other(response)
        logging.info(response)
        final_relation = self._parse_final_relation(response, state.relation_candidates)
        state.final_relation = final_relation
        state.confidence = self._calculate_confidence(
            final_relation, state.relation_candidates
        )

        total_time = time.time() - start_time
        self._record_processing_time(state, "relation_selection", total_time)
        self._add_reasoning_step(state, f"最终选择：{final_relation}")

        return state

    def _parse_final_relation(self, response: str, candidates: List[str]) -> str:
        data = json.loads(response)
        if data:
            relation = data["relation"]
            
            # Normalize English to Chinese
            from utils.validators import RelationValidator
            normalized_relation = RelationValidator.normalize_relation(relation)
            
            if RelationValidator.is_valid_relation(normalized_relation):
                return normalized_relation

        return candidates[0] if candidates else "未知关系"

    def _calculate_confidence(self, relation: str, candidates: List[str]) -> float:
        if not candidates:
            return 0.0
        if relation == candidates[0]:
            return 0.9
        elif relation in candidates:
            return 0.7
        else:
            return 0.5
