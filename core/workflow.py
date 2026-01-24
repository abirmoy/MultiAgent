from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from models.llm_client import LLMClient
from typing import Dict
from core.state import AgentState
from nodes.base_node import BaseNode
from nodes.planner import PlanningNode
from nodes.context_extractor import ContextExtractor
from nodes.interaction_analyzer import InteractionAnalyzer
from nodes.candidate_generator import CandidateGenerator
from nodes.relation_selector import RelationSelector


class WorkflowBuilder:
    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client
        self.nodes = self._initialize_nodes()

    def _initialize_nodes(self) -> Dict[str, BaseNode]:
        return {
            "planner": PlanningNode(self.llm_client),
            "context_extractor": ContextExtractor(self.llm_client),
            "interaction_analyzer": InteractionAnalyzer(self.llm_client),
            "candidate_generator": CandidateGenerator(self.llm_client),
            "relation_selector": RelationSelector(self.llm_client),
        }

    def build_workflow(self) -> CompiledStateGraph:
        workflow = StateGraph(AgentState)

        for node_name, node_instance in self.nodes.items():
            workflow.add_node(node_name, node_instance.process)

        # workflow.set_entry_point("context_extractor")
        # workflow.add_edge("context_extractor", "interaction_analyzer")
        # workflow.add_edge("interaction_analyzer", "candidate_generator")
        # workflow.add_edge("candidate_generator", "relation_selector")
        # workflow.add_edge("relation_selector", END)
        workflow.set_entry_point("planner")
        workflow.add_edge("planner", END)

        return workflow.compile()

    def get_planning_node(self) -> BaseNode:
        return self.nodes["planner"]
