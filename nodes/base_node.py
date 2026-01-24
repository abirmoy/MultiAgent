from abc import ABC, abstractmethod
from core.state import AgentState
from models.llm_client import LLMClient


class BaseNode(ABC):
    def __init__(self, llm_client: LLMClient) -> None:
        super().__init__()
        self.llm_client = llm_client

    @abstractmethod
    def process(self, state: AgentState) -> AgentState:
        pass

    def _add_reasoning_step(self, state: AgentState, step: str) -> None:
        state.reasoning_steps.append(f"[{self.__class__.__name__}] {step}")

    def _record_processing_time(
        self, state: AgentState, node_name: str, time_taken: float
    ) -> None:
        state.processing_time[node_name] = time_taken
