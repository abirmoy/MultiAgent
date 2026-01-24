import time
import logging

from nodes.base_node import BaseNode
from core.state import AgentState
from config.settings import settings
from utils.text_processor import TextProcessor


class ContextExtractor(BaseNode):
    def process(self, state: AgentState) -> AgentState:
        start_time = time.time()

        logging.info("\n")
        logging.info("===== 实体上下文提取")
        context_window_size = settings.TEXT_PROCESSING["context_window_size"]

        state.entity_context = {
            state.entity1.entity: TextProcessor.extract_entity_context(
                state.input_text, state.entity1, context_window_size
            ),
            state.entity2.entity: TextProcessor.extract_entity_context(
                state.input_text, state.entity2, context_window_size
            ),
        }

        processing_time = time.time() - start_time
        self._record_processing_time(state, "context_extraction", processing_time)
        self._add_reasoning_step(state, "实体上下文提取完成")
        logging.info(state.entity_context)

        return state
