import time

from typing import Dict, Callable, Optional
from core.state import AgentState
from plans.base_plan import ExecutionPlan, PlanNode, NodeType


class PlanExecutor:
    def __init__(self, node_registry: Dict[str, Callable]) -> None:
        self.node_registry = node_registry
        self.execution_history = []

    def execute_plan(self, plan: ExecutionPlan, state: AgentState) -> AgentState:
        state.reasoning_steps.append(f"开始执行计划: {plan.plan_id}")
        state.reasoning_steps.append(f"计划理由: {plan.reasoning}")

        for node_id in plan.execution_order:
            node = self._get_node_by_id(plan, node_id)
            if node:
                state = self._execute_node(node, state)

        state.reasoning_steps.append("计划执行完成")
        return state

    def _get_node_by_id(self, plan: ExecutionPlan, node_id: str) -> Optional[PlanNode]:
        for node in plan.nodes:
            if node.node_id == node_id:
                return node
        return None

    def _evaluate_optional_node(self, node: PlanNode, state: AgentState) -> bool:
        if node.node_type == NodeType.CUSTOM_ANALYSIS:
            if state.confidence and state.confidence < 0.6:
                return True
        return False

    def _execute_node(self, node: PlanNode, state: AgentState) -> AgentState:
        start_time = time.time()
        state.reasoning_steps.append(f"执行节点: {node.node_id} - {node.description}")

        if node.node_id in self.node_registry:
            try:
                state = self.node_registry[node.node_id](state)
                execution_time = time.time() - start_time
                state.processing_time[node.node_id] = execution_time
                state.reasoning_steps.append(f"节点 {node.node_id} 执行成功")
            except Exception as e:
                state.reasoning_steps.append(f"节点 {node.node_id} 执行失败: {str(e)}")
                print("执行异常")
        else:
            state.reasoning_steps.append(f"未知节点: {node.node_id}")
            print("未知节点")

        return state
    

