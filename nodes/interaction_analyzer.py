import time
import logging

from nodes.base_node import BaseNode
from core.state import AgentState
# from models.prompt import analysis_prompt
from models.prompt_selector import analysis_prompt
from utils.text_processor import TextProcessor


class InteractionAnalyzer(BaseNode):
    def process(self, state: AgentState) -> AgentState:
        start_time = time.time()
        logging.info("\n")
        logging.info("===== 交互分析")

        prompt = analysis_prompt(state)
        analysis = self.llm_client.generate_response(prompt)

        analysis = TextProcessor.remove_other(analysis)
        state.interaction_analysis = analysis
        logging.info(analysis)

        total_time = time.time() - start_time
        self._record_processing_time(state, "interaction_analysis", total_time)
        self._add_reasoning_step(state, f"交互分析完成：{analysis[:100]}")

        return state
