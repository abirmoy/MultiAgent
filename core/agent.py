from core.state import AgentState
from core.state import StateManager
from core.workflow import WorkflowBuilder
from models.llm_client import LLMClient
from plans.plan_executor import PlanExecutor


class ChemicalRelationAgent:
    def __init__(self) -> None:
        self.llm_client = LLMClient()
        self.workflow_builder = WorkflowBuilder(self.llm_client)
        self.workflow = self.workflow_builder.build_workflow()
        self.plan_executor = self._initialize_plan_executor()

    def _initialize_plan_executor(self) -> PlanExecutor:
        node_registry = {
            "extract_context": self._execute_context_extraction,
            "analyze_interaction": self._execute_interaction_analysis,
            "generate_candidates": self._execute_candidate_generation,
            "select_relation": self._execute_relation_selection,
        }

        return PlanExecutor(node_registry)

    def process(
        self,
        text: str,
        entity1: str,
        entity1_start: int,
        entity1_end: int,
        entity2: str,
        entity2_start: int,
        entity2_end: int,
    ) -> AgentState:
        initial_state = StateManager.create_initial_state(
            text,
            entity1,
            entity1_start,
            entity1_end,
            entity2,
            entity2_start,
            entity2_end,
        )

        if not StateManager.validate_state(initial_state):
            raise ValueError("输入状态无效")

        planning_node = self.workflow_builder.get_planning_node()
        state_with_plan = planning_node.process(initial_state)

        if not state_with_plan.execution_plan:
            raise Exception("execution_plan 为空")

        final_state = self.plan_executor.execute_plan(
            state_with_plan.execution_plan, state_with_plan
        )

        return final_state

    def _execute_context_extraction(self, state: AgentState) -> AgentState:
        from nodes.context_extractor import ContextExtractor

        extractor = ContextExtractor(self.llm_client)
        return extractor.process(state)

    def _execute_interaction_analysis(self, state: AgentState) -> AgentState:
        from nodes.interaction_analyzer import InteractionAnalyzer

        analyzer = InteractionAnalyzer(self.llm_client)
        return analyzer.process(state)

    def _execute_candidate_generation(self, state: AgentState) -> AgentState:
        from nodes.candidate_generator import CandidateGenerator

        generator = CandidateGenerator(self.llm_client)
        return generator.process(state)

    def _execute_relation_selection(self, state: AgentState) -> AgentState:
        from nodes.relation_selector import RelationSelector

        selector = RelationSelector(self.llm_client)
        return selector.process(state)
