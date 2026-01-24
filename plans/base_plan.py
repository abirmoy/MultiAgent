from typing import List
from pydantic import BaseModel, Field
from enum import Enum


class NodeType(str, Enum):
    CONTEXT_EXTRACTION = "context_extraction"
    INTERACTION_ANALYSIS = "interaction_analysis"
    CANDIDATE_GENERATION = "candidate_generation"
    RELATION_SELECTION = "relation_selection"
    CUSTOM_ANALYSIS = "custom_analysis"


class PlanNode(BaseModel):
    node_id: str
    node_type: NodeType
    description: str
    dependencies: List[str] = Field(default_factory=list)
    expected_output: str
    is_optional: bool = Field(False)


class ExecutionPlan(BaseModel):
    plan_id: str
    nodes: List[PlanNode]
    execution_order: List[str]
    total_steps: int
    reasoning: str


class PlanTemplate:
    @staticmethod
    def get_basic_plan() -> ExecutionPlan:
        return ExecutionPlan(
            plan_id="basic_plan",
            nodes=[
                PlanNode(
                    node_id="extract_context",
                    node_type=NodeType.CONTEXT_EXTRACTION,
                    description="提取实体上下文信息",
                    dependencies=[],
                    expected_output="实体上下文字典",
                    is_optional=False,
                ),
                PlanNode(
                    node_id="analyze_interaction",
                    node_type=NodeType.INTERACTION_ANALYSIS,
                    description="分析化学相互作用",
                    dependencies=["extract_context"],
                    expected_output="交互分析报告",
                    is_optional=False,
                ),
                PlanNode(
                    node_id="generate_candidates",
                    node_type=NodeType.CANDIDATE_GENERATION,
                    description="生成候选关系",
                    dependencies=["analyze_interaction"],
                    expected_output="候选关系列表",
                    is_optional=False,
                ),
                PlanNode(
                    node_id="select_relation",
                    node_type=NodeType.RELATION_SELECTION,
                    description="选择最终关系",
                    expected_output="最终关系和置信度",
                    is_optional=False,
                ),
            ],
            execution_order=[
                "extract_context",
                "analyze_interaction",
                "generate_candidates",
                "select_relation",
            ],
            total_steps=4,
            reasoning="标准化学关系抽取流程",
        )
