from core.state import AgentState
from config.relations import CHEMICAL_RELATIONS


def analysis_prompt(state: AgentState) -> str:
    return f"""
请分析以下化学文本中两个实体之间的相互作用：

文本内容：{state.input_text}

实体信息：
- 实体1：{state.entity1.entity}
- 实体1上下文：{state.entity_context[state.entity1.entity]}
- 实体2：{state.entity2.entity}
- 实体2上下文：{state.entity_context[state.entity2.entity]}

请详细分析这两个实体之间可能存在的化学相互作用，包括：
1. 是否发生化学反应
2. 是否存在化学关系
3. 其他化学或物理相互作用

请提供详细的分析：
/no_think
"""


left = "{"
right = "}"


def candidate_prompt(state: AgentState) -> str:
    return f"""
基于以下分析，从预定义关系列表中选择3个最合适的化学关系：

交互分析：{state.interaction_analysis}

预定义关系列表：{",".join(CHEMICAL_RELATIONS)}

请输出3个最可能的候选关系，按可能性从高到低排序。

输出格式：

{left}
    "relations": ["关系1", "关系2", "关系3"]
{right}

严格按照规定的格式输出，不要添加额外的输出
/no_think
"""


def selection_prompt(state: AgentState) -> str:
    return f"""
请从以下候选关系中为实体对 ({state.entity1.entity}, {state.entity2.entity}) 选择最准确的关系：

候选关系：{", ".join(state.relation_candidates)}
原始文本：{state.input_text}
交互分析：{state.interaction_analysis}

请严格从候选关系中选择一个最准确的关系，并简要说明理由。

输出格式：

{left}
    "relation": "关系的名称",
    "reason": "这么选择的理由"
{right}

严格按照规定格式输出，不要添加额外的输出
/no_think
"""


# def plan_prompt(state: AgentState) -> str:
#     return f"""
# 请为以下化学关系抽取任务指定详细的执行计划：

# 任务信息：
# - 文本：{state.input_text}
# - 实体1：{state.entity1.entity}
# - 实体2：{state.entity2.entity}

# 请设计一个包含多个步骤的执行计划，每个步骤包括：
# 1. 步骤ID
# 2. 步骤类型
# 3. 步骤描述
# 4. 依赖步骤
# 5. 预期输出（用一句话描述即可）

# 可用的步骤ID：
# - extract_context
# - analyze_interaction
# - generate_candidates
# - select_relation

# 可用步骤类型：
# - context_extraction: 提取实体上下文信息
# - interaction_analysis: 分析化学相互作用
# - candidate_generation: 生成候选关系
# - relation_selection: 选择最终关系

# 请以JSON格式输出计划，包含以下字段：
# - plan_id: 计划标识
# - nodes: 节点列表（每个节点包含node_id, node_type, description, dependencies, expected_output）
# - execution_order: 执行顺序
# - total_steps: 总步骤数
# - reasoning: 计划制定理由

# 请确保计划合理完整，严格按照要求输出，不要输出任何额外的内容。
# /no_think
# """

def plan_prompt(state: AgentState) -> str:
    return f"""
请为以下化学关系抽取任务指定详细的执行计划：

任务信息：
- 文本：{state.input_text}
- 实体1：{state.entity1.entity}
- 实体2：{state.entity2.entity}

请设计一个包含多个步骤的执行计划，每个步骤包括：
1. 步骤ID（必须使用以下固定ID：extract_context, analyze_interaction, generate_candidates, select_relation）
2. 步骤类型
3. 步骤描述
4. 依赖步骤
5. 预期输出（用一句话描述即可）

可用步骤ID（必须使用这些）：
- extract_context: 提取实体上下文信息
- analyze_interaction: 分析化学相互作用  
- generate_candidates: 生成候选关系
- select_relation: 选择最终关系

可用步骤类型：
- context_extraction: 提取实体上下文信息
- interaction_analysis: 分析化学相互作用
- candidate_generation: 生成候选关系
- relation_selection: 选择最终关系

请以JSON格式输出计划，包含以下字段：
- plan_id: 计划标识
- nodes: 节点列表（每个节点必须包含node_id, node_type, description, dependencies, expected_output）
- execution_order: 执行顺序
- total_steps: 总步骤数
- reasoning: 计划制定理由

重要：node_id 必须使用上面指定的固定ID（extract_context, analyze_interaction, generate_candidates, select_relation）

请确保计划合理完整，严格按照要求输出，不要输出任何额外的内容。
/no_think
"""