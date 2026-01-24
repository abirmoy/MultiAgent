from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from plans.base_plan import ExecutionPlan


class CheEntity(BaseModel):
    entity: str
    start_idx: int
    end_idx: int


class AgentState(BaseModel):
    input_text: str
    entity1: CheEntity
    entity2: CheEntity

    execution_plan: Optional[ExecutionPlan] = Field(default=None)

    entity_context: Dict[str, str] = Field(default_factory=dict)
    relation_candidates: List[str] = Field(default_factory=list)
    interaction_analysis: Optional[str] = Field(default=None)

    final_relation: Optional[str] = Field(default=None)
    confidence: Optional[float] = Field(default=None)

    reasoning_steps: List[str] = Field(default_factory=list)
    processing_time: Dict[str, float] = Field(default_factory=dict)
    plan_execution_log: List[str] = Field(default_factory=list)


class StateManager:
    @staticmethod
    def create_initial_state(
        text: str,
        entity1: str,
        entity1_start: int,
        entity1_end: int,
        entity2: str,
        entity2_start: int,
        entity2_end: int,
    ) -> AgentState:
        return AgentState(
            input_text=text,
            entity1=CheEntity(
                entity=entity1, start_idx=entity1_start, end_idx=entity1_end
            ),
            entity2=CheEntity(
                entity=entity2, start_idx=entity2_start, end_idx=entity2_end
            ),
        )

    @staticmethod
    def validate_state(state: AgentState) -> bool:
        if not state.input_text.strip():
            return False
        if not state.entity1.entity.strip() or not state.entity2.entity.strip():
            return False
        return True
