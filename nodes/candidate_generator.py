import time
import json
import logging

from typing import List
from nodes.base_node import BaseNode
from core.state import AgentState
from config.settings import settings
# from models.prompt import candidate_prompt
from models.prompt_selector import candidate_prompt
from utils.validators import RelationValidator
from utils.text_processor import TextProcessor


class CandidateGenerator(BaseNode):
    def process(self, state: AgentState) -> AgentState:
        start_time = time.time()

        logging.info("\n")
        logging.info("===== 生成候选关系")

        prompt = candidate_prompt(state)
        response = self.llm_client.generate_response(prompt, max_tokens=100)

        response = TextProcessor.remove_other(response)
        candidates = self._parse_candidates(response)
        state.relation_candidates = candidates
        logging.info(response)

        total_time = time.time() - start_time
        self._record_processing_time(state, "candidate_generation", total_time)
        self._add_reasoning_step(state, f"生成候选关系：{candidates}")

        return state

    def _parse_candidates(self, response: str) -> List[str]:
        data = json.loads(response)
        candidates = [cand.strip() for cand in data["relations"]]
        
        # Normalize English names to Chinese
        from utils.validators import RelationValidator
        normalized_candidates = [RelationValidator.normalize_relation(cand) for cand in candidates]
        
        valid_candidates = [
            cand for cand in normalized_candidates 
            if RelationValidator.is_valid_relation(cand)
        ]
        return valid_candidates[: settings.TEXT_PROCESSING["max_candidates"]]