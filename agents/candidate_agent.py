# ./agents/candidate_agent.py - UPDATED WITH CORRECT HIERARCHY
from typing import Dict, Any
from agents.base_agent import BaseAgent
from config.relations import rl


class CandidateAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "candidate_agent")
    
    def execute(self, state) -> str:
        """Generate 3 candidate relations - return RAW LLM response"""
        print(f"[CandidateAgent] Generating 3 candidate relations...")
        
        try:
            # Get all 4 agent analyses
            property_analysis = state.agent_results.get('property', 'No property analysis')
            syntactic_analysis = state.agent_results.get('syntactic', 'No syntactic analysis')
            context_analysis = state.agent_results.get('context', 'No context analysis')
            mechanism_analysis = state.agent_results.get('mechanism', 'No mechanism analysis')
            
            # Get all relations from rl
            all_relations = self._get_all_relations_from_rl()
            if not all_relations:
                return "ERROR: Failed to load relations data"
            
            # Build improved prompt with CORRECT hierarchy guidance
            prompt = self._build_prompt_with_correct_hierarchy(
                state.entity1.entity,
                state.entity2.entity,
                property_analysis,
                syntactic_analysis,
                context_analysis,
                mechanism_analysis,
                all_relations
            )
            
            # Get LLM response
            response = self.llm_client.generate_response(prompt, max_tokens=500)
            print(f"[CandidateAgent] LLM response received ({len(response)} chars)")
            print(f"[CandidateAgent] First 300 chars: {response[:300]}...")
            
            # Return RAW response - NO PARSING
            return response
            
        except Exception as e:
            error_msg = f"Candidate generation failed: {str(e)}"
            print(f"[CandidateAgent] ERROR: {error_msg}")
            return f"ERROR: {error_msg}"
    
    def _get_all_relations_from_rl(self) -> list:
        """Get all 51 relations using rl object"""
        relations = []
        try:
            # Get all valid label IDs (1 to 51)
            for label_id in range(1, 52):
                if hasattr(rl, 'is_valid_label_id') and rl.is_valid_label_id(label_id):
                    relation_name = rl.get_relation(label_id)
                    top_level = rl.get_top(relation_name)
                    # Create a description including hierarchy info
                    description = f"Top-level: {top_level}, LabelId: {label_id}"
                    relations.append((relation_name, description))
                elif hasattr(rl, 'rd') and label_id in rl.rd:
                    # Fallback if is_valid_label_id doesn't exist
                    relation_name = rl.rd[label_id]
                    top_level = rl.get_top(relation_name)
                    description = f"Top-level: {top_level}, LabelId: {label_id}"
                    relations.append((relation_name, description))
            
            print(f"[CandidateAgent] Loaded {len(relations)} relations from rl")
            return relations
        except Exception as e:
            print(f"[CandidateAgent] Error getting relations from rl: {e}")
            return []
    
    def _build_prompt_with_correct_hierarchy(self, entity1: str, entity2: str,
                                           prop_analysis: str, syn_analysis: str,
                                           ctx_analysis: str, mech_analysis: str,
                                           all_relations: list) -> str:
        """Build prompt with CORRECT hierarchy guidance"""
        
        # Group relations by top-level for better understanding
        grouped = {}
        for rel_name, rel_desc in all_relations:
            try:
                top_level = rel_desc.split("Top-level: ")[1].split(",")[0]
                if top_level not in grouped:
                    grouped[top_level] = []
                grouped[top_level].append(rel_name)
            except:
                continue
        
        # Build relations list grouped by category
        relations_text = "AVAILABLE CHEMICAL RELATIONS (grouped by category):\n\n"
        for top_level, relations in grouped.items():
            relations_text += f"{top_level}:\n"
            for rel in sorted(relations):
                relations_text += f"  - {rel}\n"
            relations_text += "\n"
        
        # Build analyses section
        analyses_text = f"""
ANALYSES FROM 4 SPECIALIZED AGENTS:

1. PROPERTY ANALYSIS (chemical properties):
{self._truncate(prop_analysis, 300)}

2. SYNTACTIC ANALYSIS (grammatical relationship):
{self._truncate(syn_analysis, 300)}

3. CONTEXT ANALYSIS (reaction conditions):
{self._truncate(ctx_analysis, 300)}

4. MECHANISM ANALYSIS (reaction mechanism - MOST IMPORTANT):
{self._truncate(mech_analysis, 300)}
"""
        
        # Build CORRECT hierarchy explanation
        correct_hierarchy_explanation = """
CORRECT HIERARCHY STRUCTURE:

1. 包含 (Contains) - Entity1 contains Entity2
2. 组成与结构 (Composition & Structure) - Structural relationships
   ├── 元素组成 (Element Composition)
   ├── 官能团归属 (Functional Group Belonging)
   └── 混合物组分 (Mixture Component)

3. 属性 (Attributes) - Properties and characteristics
   ├── 中间体 (Intermediate)
   ├── 衍生物 (Derivative)
   ├── 参照物 (Reference Substance)
   ├── 同种物质 (Same Substance)
   ├── 配位体 (Ligand)
   ├── 同类物质 (Similar Substance)
   ├── 同系物 (Homologue)
   ├── 烷基衍生物 (Alkyl Derivative)
   └── 副产物 (Byproduct)

4. 反应与转化 (Reaction & Transformation) - MOST IMPORTANT FOR REACTIONS
   ├── 反应生成 (Reaction Generation) - Specific reaction types that produce something
   │   ├── 取代反应 (Substitution Reaction)
   │   ├── 加成反应 (Addition Reaction)
   │   ├── 消去反应 (Elimination Reaction)
   │   ├── 聚合反应 (Polymerization Reaction)
   │   ├── 氧化反应 (Oxidation Reaction)
   │   ├── 还原反应 (Reduction Reaction)
   │   ├── 酯化反应 (Esterification Reaction)
   │   ├── 水解反应 (Hydrolysis Reaction)
   │   ├── 置换反应 (Displacement Reaction) - LabelId: 39
   │   └── 复分解反应 (Double Displacement Reaction) - LabelId: 43
   ├── 反应作用 (Reaction Effects) - Roles/agents affecting reactions
   │   ├── 调控反应进程 (Reaction Process Control)
   │   ├── 催化作用（催化剂） (Catalysis - Catalyst)
   │   ├── 氧化作用（氧化剂） (Oxidation - Oxidizing Agent)
   │   ├── 还原作用（还原剂） (Reduction - Reducing Agent)
   │   ├── 抑制作用（抑制剂） (Inhibition - Inhibitor)
   │   ├── 引发作用（引发剂） (Initiation - Initiator)
   │   ├── 调节作用（酸碱调节剂等） (Regulation - Acid/Base Regulator)
   │   ├── 络合作用（络合剂） (Complexation - Complexing Agent)
   │   ├── 萃取作用（萃取剂） (Extraction - Extracting Agent)
   │   ├── 干燥作用（干燥剂） (Drying - Drying Agent)
   │   └── 阻聚作用（阻聚剂） (Polymerization Inhibition - Polymerization Inhibitor)
   ├── 副产物生成 (Byproduct Generation)
   ├── 官能团脱除 (Functional Group Removal)
   └── 分解反应 (Decomposition Reaction) - LabelId: 51

5. 其他 (Others) - Miscellaneous relationships
   ├── 影响 (Influence)
   ├── 变化（有产物） (Change with Product)
   ├── 溶解 (Dissolution)
   └── 物理变化 (Physical Change)

6. 共同组成物 (Common Components) - Shared components
   ├── 共同反应物 (Common Reactant)
   └── 共同产物 (Common Product)

IMPORTANT DECISION RULES:
1. If mechanism analysis shows a SPECIFIC reaction type (displacement, oxidation, etc.), choose that specific reaction
2. If entity plays a ROLE in reaction (catalyst, inhibitor, etc.), choose the appropriate role relation
3. Only use general categories (反应与转化, 反应生成, 反应作用) when specific type cannot be determined
4. MECHANISM ANALYSIS is the most important - it often specifies exact reaction type
"""
        
        # Build full prompt
        prompt = f"""
You are a chemical relation expert. Suggest 3 most likely chemical relations between "{entity1}" and "{entity2}" based on the analyses below.

{correct_hierarchy_explanation}

{relations_text}

{analyses_text}

INSTRUCTIONS:
1. Choose ONLY from the relations listed above
2. Select the 3 MOST SPECIFIC and MOST APPROPRIATE relations based on the analyses
3. Pay SPECIAL ATTENTION to MECHANISM ANALYSIS - it shows the exact reaction type
4. Order from MOST likely to LEAST likely
5. For each relation, provide ONE LINE explanation in English
6. Explanations MUST reference the agent analyses, especially mechanism analysis
7. Use the CORRECT hierarchy structure shown above

OUTPUT FORMAT (MUST FOLLOW EXACTLY):
1. [Chinese Relation Name 1] - [One line English explanation based on analyses]
2. [Chinese Relation Name 2] - [One line English explanation based on analyses]
3. [Chinese Relation Name 3] - [One line English explanation based on analyses]

Return ONLY the 3 relations in the exact format above. No additional text.
"""
        return prompt
    
    def _truncate(self, text: str, max_len: int) -> str:
        """Safely truncate text"""
        if not isinstance(text, str):
            return "No analysis available"
        if len(text) > max_len:
            return text[:max_len] + "..."
        return text