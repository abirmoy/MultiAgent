import time
import json
import logging

from typing import Dict, Any
from nodes.base_node import BaseNode
from core.state import AgentState
from plans.base_plan import ExecutionPlan, PlanNode, NodeType, PlanTemplate
# from models.prompt import plan_prompt
from models.prompt_selector import plan_prompt
from utils.text_processor import TextProcessor


class PlanningNode(BaseNode):
    def process(self, state: AgentState) -> AgentState:
        start_time = time.time()

        plan = self._generate_custom_plan(state)
        state.execution_plan = plan

        processing_time = time.time() - start_time
        self._record_processing_time(state, "planning", processing_time)
        self._add_reasoning_step(state, f"生成执行计划: {plan.plan_id})")

        return state

    def _generate_custom_plan(self, state: AgentState) -> ExecutionPlan:
        logging.info("\n")
        logging.info("===== 生成执行计划")
        prompt = plan_prompt(state)
        response = self.llm_client.generate_response(prompt)
        response = TextProcessor.remove_other(response)
        logging.info(response)

        try:
            plan_data = json.loads(response)
            return self._parse_plan(plan_data)
        except json.JSONDecodeError as e:
            logging.info(f"JSON 解析异常：{e}")
            return PlanTemplate.get_basic_plan()

    def _parse_plan(self, plan_data: Dict[str, Any]) -> ExecutionPlan:
        nodes = []
        for node_data in plan_data.get("nodes", []):
            node = PlanNode(
                node_id=node_data.get("node_id", ""),
                node_type=NodeType(node_data.get("node_type", "context_extraction")),
                description=node_data.get("description", ""),
                dependencies=node_data.get("dependencies", []),
                expected_output=node_data.get("expected_output", ""),
                is_optional=node_data.get("is_optional", False),
            )
            nodes.append(node)

        return ExecutionPlan(
            plan_id=plan_data.get("plan_id", "custom_plan"),
            nodes=nodes,
            execution_order=plan_data.get("execution_order", []),
            total_steps=plan_data.get("total_steps", len(nodes)),
            reasoning=plan_data.get("reasoning", "自动生成的定制计划"),
        )

def _parse_plan(self, plan_data: Dict[str, Any]) -> ExecutionPlan:
    # Step 3: Add validation (optional but recommended)
    valid_node_ids = {"extract_context", "analyze_interaction", "generate_candidates", "select_relation"}
    
    nodes = []
    for node_data in plan_data.get("nodes", []):
        node_id = node_data.get("node_id", "")
        
        # Validate node_id
        if node_id not in valid_node_ids:
            print(f"[WARNING] Invalid node_id '{node_id}' found. Must be one of {valid_node_ids}")
            # Map to valid ID based on type
            node_type = node_data.get("node_type", "")
            if "context" in node_type.lower():
                node_id = "extract_context"
            elif "interaction" in node_type.lower():
                node_id = "analyze_interaction"
            elif "candidate" in node_type.lower():
                node_id = "generate_candidates"
            elif "relation" in node_type.lower():
                node_id = "select_relation"
            else:
                node_id = "extract_context"  # default
        
        # Step 2: Create PlanNode with correct parameters
        node = PlanNode(
            node_id=node_id,
            node_type=NodeType(node_data.get("node_type", "context_extraction")),
            description=node_data.get("description", ""),
            dependencies=node_data.get("dependencies", []),
            expected_output=node_data.get("expected_output", ""),
            is_optional=node_data.get("is_optional", False),
        )
        nodes.append(node)

    # Step 2: Create ExecutionPlan with correct parameters
    return ExecutionPlan(
        plan_id=plan_data.get("plan_id", "custom_plan"),
        nodes=nodes,
        execution_order=plan_data.get("execution_order", []),
        total_steps=plan_data.get("total_steps", len(nodes)),
        reasoning=plan_data.get("reasoning", "自动生成的定制计划"),
    )