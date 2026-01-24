from core.state import AgentState
from config.relations import CHEMICAL_RELATIONS

def analysis_prompt(state: AgentState) -> str:
    return f"""
Please analyze the chemical interaction between two entities in the following text:

Text: {state.input_text}

Entity Information:
- Entity 1: {state.entity1.entity}
- Entity 1 Context: {state.entity_context.get(state.entity1.entity, '')}
- Entity 2: {state.entity2.entity}
- Entity 2 Context: {state.entity_context.get(state.entity2.entity, '')}

Please analyze in detail the possible chemical interactions between these two entities, including:
1. Whether a chemical reaction occurs
2. If there is a chemical relationship
3. Other chemical or physical interactions

Provide detailed analysis:
"""

def candidate_prompt(state: AgentState) -> str:
    return f"""
Based on the following analysis, select the 3 most appropriate chemical relations from the predefined list.

Important: You MUST use the EXACT Chinese relation names from this list:
{", ".join(CHEMICAL_RELATIONS)}

Interaction Analysis: {state.interaction_analysis}

Please output 3 most likely candidate relations, sorted from most to least probable.

Output format:
{{
    "relations": ["反应与转化", "组成与结构", "属性"]
}}

Output strictly in the specified format with Chinese relation names, no additional text.
"""

def selection_prompt(state: AgentState) -> str:
    return f"""
Please select the most accurate relation for the entity pair ({state.entity1.entity}, {state.entity2.entity}) from the candidate relations.

Candidate Relations: {", ".join(state.relation_candidates)}
Original Text: {state.input_text}
Interaction Analysis: {state.interaction_analysis}

Important: You MUST select from these exact Chinese relation names: {", ".join(CHEMICAL_RELATIONS)}

Please select exactly one relation using the Chinese name and briefly explain your reasoning.

Output format:
{{
    "relation": "反应与转化",
    "reason": "reason for selection in English"
}}

Output strictly in the specified format, no additional text.
"""
def plan_prompt(state: AgentState) -> str:
    return f"""
Please create a detailed execution plan in English for the following chemical relation extraction task:

Task Information:
- Text: {state.input_text}
- Entity 1: {state.entity1.entity}
- Entity 2: {state.entity2.entity}

Design an execution plan with multiple steps, each step should include:
1. Step ID (must use these fixed IDs: extract_context, analyze_interaction, generate_candidates, select_relation)
2. Step type
3. Step description (in English)
4. Dependencies
5. Expected output (in English, one sentence description)

Available Step IDs (must use these):
- extract_context: Extract entity context information
- analyze_interaction: Analyze chemical interactions
- generate_candidates: Generate candidate relations
- select_relation: Select final relation

Available Step Types:
- context_extraction: Extract entity context information
- interaction_analysis: Analyze chemical interactions
- candidate_generation: Generate candidate relations
- relation_selection: Select final relation

Output in JSON format with these fields:
- plan_id: Plan identifier
- nodes: List of nodes (each with node_id, node_type, description, dependencies, expected_output)
- execution_order: Execution order
- total_steps: Total steps
- reasoning: Plan reasoning (in English)

Important: node_id must use the specified fixed IDs (extract_context, analyze_interaction, generate_candidates, select_relation)

Ensure the plan is reasonable and complete, output strictly as required.
"""