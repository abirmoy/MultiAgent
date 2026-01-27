from core.state import AgentState
from core.state import StateManager
from core.workflow import WorkflowBuilder
from models.llm_client import LLMClient
from plans.plan_executor import PlanExecutor
from typing import Optional
from config.relations import rl


class ChemicalRelationAgent:
    def __init__(self, use_multi_agent: bool = True) -> None:
        self.llm_client = LLMClient()
        self.use_multi_agent = use_multi_agent
        
        if use_multi_agent:
            try:
                from agents.orchestrator import MultiAgentOrchestrator
                self.orchestrator = MultiAgentOrchestrator(self.llm_client)
                self.multi_agent_available = True
                print(f"[Agent] Multi-agent system initialized with orchestrator")
            except ImportError as e:
                print(f"[WARNING] Multi-agent system not available: {e}")
                self.multi_agent_available = False
                self.use_multi_agent = False
                self._initialize_single_agent()
        else:
            self._initialize_single_agent()
    
    def _initialize_single_agent(self):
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
        use_multi_agent: Optional[bool] = None
    ) -> AgentState:
        # Determine mode
        if use_multi_agent is not None:
            current_mode = use_multi_agent
        else:
            current_mode = self.use_multi_agent
        
        # Create initial state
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
            raise ValueError("Invalid input state")
        
        # Process using the selected mode
        if current_mode and self.multi_agent_available:
            print(f"[Agent] Using multi-agent system")
            final_state = self.orchestrator.process(initial_state)
            
            # Extract labelId if available from validator
            if hasattr(final_state, 'agent_results') and 'validator' in final_state.agent_results:
                validator_result = final_state.agent_results['validator']
                if 'labelId' in validator_result:
                    final_state.label_id = validator_result['labelId']
                    final_state.specific_relation = validator_result.get('final_relation', final_state.final_relation)
                else:
                    # Map final_relation to labelId
                    final_state.label_id = rl.get_label_id(final_state.final_relation)
                    final_state.specific_relation = final_state.final_relation
        else:
            print("[Agent] Using single agent system")
            final_state = self._process_single_agent(initial_state)
            # For single agent, we only have top-level
            final_state.label_id = -1  # Unknown
            final_state.specific_relation = final_state.final_relation
        
        return final_state
    
    def _process_single_agent(self, state: AgentState) -> AgentState:
        planning_node = self.workflow_builder.get_planning_node()
        state_with_plan = planning_node.process(state)
        
        if not state_with_plan.execution_plan:
            raise Exception("Execution plan is empty")
        
        final_state = self.plan_executor.execute_plan(
            state_with_plan.execution_plan, state_with_plan
        )
        return final_state
    
    # Single agent execution methods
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