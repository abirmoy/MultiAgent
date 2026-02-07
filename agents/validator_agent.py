# ./agents/validator_agent.py - UPDATED WITH CORRECT HIERARCHY
from typing import Dict, Any
import json
import re
from agents.base_agent import BaseAgent
from config.relations import rl


class ValidatorAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "validator_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        """Validate and select final relation - sees all raw outputs"""
        print(f"[ValidatorAgent] Starting final validation...")
        
        try:
            # Get ALL inputs
            entity1 = state.entity1.entity if hasattr(state, 'entity1') else "Unknown"
            entity2 = state.entity2.entity if hasattr(state, 'entity2') else "Unknown"
            text = state.input_text[:300] if hasattr(state, 'input_text') else "No text"
            
            # Get all 4 agent analyses
            property_analysis = state.agent_results.get('property', 'No property analysis')
            syntactic_analysis = state.agent_results.get('syntactic', 'No syntactic analysis')
            context_analysis = state.agent_results.get('context', 'No context analysis')
            mechanism_analysis = state.agent_results.get('mechanism', 'No mechanism analysis')
            
            # Get candidate agent output
            candidate_output = state.agent_results.get('candidate', 'No candidate suggestions')
            
            # Get all relations from rl
            all_relations = self._get_all_relations_from_rl()
            if not all_relations:
                return self._create_error_result("Failed to load relations data")
            
            # Build comprehensive prompt
            prompt = self._build_prompt_with_correct_hierarchy(
                entity1, entity2, text,
                property_analysis, syntactic_analysis, context_analysis, mechanism_analysis,
                candidate_output, all_relations
            )
            
            # Get LLM response
            response = self.llm_client.generate_response(prompt, max_tokens=600, temperature=0.1)
            
            print(f"\n[ValidatorAgent] Raw LLM response:")
            print("-" * 60)
            print(response[:500] + "..." if len(response) > 500 else response)
            print("-" * 60)
            
            # Parse JSON response
            result = self._parse_json_response(response)
            
            # Validate result structure
            validated_result = self._validate_result(result, all_relations)
            
            print(f"[ValidatorAgent] Final decision: {validated_result.get('final_relation', 'ERROR')}")
            return validated_result
            
        except Exception as e:
            error_msg = f"Validator execution failed: {str(e)}"
            print(f"[ValidatorAgent] CRITICAL ERROR: {error_msg}")
            return self._create_error_result(error_msg)
    
    def _get_all_relations_from_rl(self) -> list:
        """Get all relations using rl object"""
        relations = []
        try:
            # Get all label IDs from rl
            for label_id in range(1, 52):
                try:
                    relation_name = rl.get_relation(label_id)
                    if relation_name != "未知关系":
                        top_level = rl.get_top(relation_name)
                        description = f"Top-level: {top_level}, LabelId: {label_id}"
                        relations.append((relation_name, description))
                except:
                    continue
            print(f"[ValidatorAgent] Loaded {len(relations)} relations from rl")
            return relations
        except Exception as e:
            print(f"[ValidatorAgent] Error getting relations from rl: {e}")
            return []
    
    def _build_prompt_with_correct_hierarchy(self, entity1: str, entity2: str, text: str,
                                           property_analysis: str, syntactic_analysis: str,
                                           context_analysis: str, mechanism_analysis: str,
                                           candidate_output: str, all_relations: list) -> str:
        """Build comprehensive validation prompt with CORRECT hierarchy explanation"""
        
        # Group relations by top-level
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
        relations_text = "ALL AVAILABLE CHEMICAL RELATIONS (grouped by category):\n\n"
        for top_level, relations in grouped.items():
            relations_text += f"{top_level}:\n"
            for rel in sorted(relations):
                relations_text += f"  - {rel}\n"
            relations_text += "\n"
        
        # Build analyses section
        analyses_text = f"""
ANALYSES FROM 4 SPECIALIZED AGENTS:

1. PROPERTY ANALYSIS (chemical properties of entities):
{self._truncate(property_analysis, 400)}

2. SYNTACTIC ANALYSIS (grammatical relationship in text):
{self._truncate(syntactic_analysis, 400)}

3. CONTEXT ANALYSIS (reaction conditions and setup):
{self._truncate(context_analysis, 400)}

4. MECHANISM ANALYSIS (reaction mechanism and steps - MOST IMPORTANT):
{self._truncate(mechanism_analysis, 400)}

5. CANDIDATE AGENT SUGGESTIONS (3 possible relations):
{candidate_output}
"""
        
        # CORRECT hierarchy explanation
        correct_hierarchy_explanation = """
CORRECT HIERARCHY STRUCTURE:

1. 包含 (Contains) - Entity1 contains Entity2
2. 组成与结构 (Composition & Structure) - Structural relationships
3. 属性 (Attributes) - Properties and characteristics
4. 反应与转化 (Reaction & Transformation) - MOST IMPORTANT FOR REACTIONS
   ├── 反应生成 (Reaction Generation) - Specific reaction types that produce something
   │   ├── 取代反应, 加成反应, 消去反应, 聚合反应, 氧化反应, 还原反应, 酯化反应, 水解反应, 置换反应, 复分解反应
   ├── 反应作用 (Reaction Effects) - Roles/agents affecting reactions
   │   ├── 催化作用（催化剂）, 氧化作用（氧化剂）, 还原作用（还原剂）, 抑制作用（抑制剂）, etc.
   ├── 副产物生成 (Byproduct Generation)
   ├── 官能团脱除 (Functional Group Removal)
   └── 分解反应 (Decomposition Reaction)
5. 其他 (Others) - Miscellaneous relationships
6. 共同组成物 (Common Components) - Shared components

KEY DECISION PRINCIPLES:
1. Choose the MOST SPECIFIC relation that accurately describes the relationship
2. For reactions: if mechanism shows specific type (oxidation, displacement), use that specific reaction
3. For roles: if entity acts as catalyst/inhibitor/etc., use the appropriate role relation
4. Only use general categories when specific type cannot be determined
5. MECHANISM ANALYSIS is most reliable for determining reaction type
6. CONTEXT ANALYSIS confirms reaction conditions
7. PROPERTY ANALYSIS helps determine structural vs attribute relations
"""
        
        # Build full prompt
        prompt = f"""
You are the FINAL CHEMICAL RELATION VALIDATOR. Your task is to choose the SINGLE correct chemical relation between "{entity1}" and "{entity2}" based on ALL available information.

{correct_hierarchy_explanation}

ORIGINAL TEXT EXCERPT:
{text}

{relations_text}

{analyses_text}

VALIDATION INSTRUCTIONS:
1. Review ALL available relations above to understand their meanings
2. Consider ALL FIVE information sources above
3. Choose the SINGLE best relation from ALL relations (not just from the 3 suggestions)
4. Apply the "MOST SPECIFIC" principle based on the CORRECT hierarchy
5. Provide detailed reasoning that references the analyses
6. MECHANISM ANALYSIS is most important for determining reaction type

OUTPUT FORMAT (MUST BE VALID JSON and NON-EMPTY):
{{
    "top_level": "correct_top_level_category_in_chinese(NON-EMPTY)",
    "final_relation": "chosen_specific_relation_name_in_chinese(NON-EMPTY)",
    "labelId": correct_numeric_label_id,
    "confidence": confidence_score_0.0_to_1.0,
    "reason": "detailed_english_explanation_referencing_all_analyses",
    "evaluation_of_candidates": "brief_assessment_of_candidate_agent_suggestions"
}}

CRITICAL RULES:
1. NONE OF THE FIELDS SHOULD BE LEFT EMPTY OR NULL. MUST FILL ALL FIELDS.
2. "top_level" MUST be the correct top-level category (6 categories: 包含, 组成与结构, 属性, 反应与转化, 其他, 共同组成物)
3. "final_relation" MUST be one of the relations listed above
4. "labelId" MUST be the correct numeric ID (1-51)
5. "confidence" MUST be between 0.0 and 1.0
6. Apply the "MOST SPECIFIC" principle - choose deepest level that applies
7. Base your decision on ALL analyses, especially mechanism analysis
8. Use the CORRECT hierarchy structure shown above

Return ONLY the JSON object with no additional text.
"""
        return prompt
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON response from LLM"""
        try:
            # Clean response
            cleaned = response.strip()
            cleaned = cleaned.replace("```json", "").replace("```", "").strip()
            
            # Find JSON object
            json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                result = json.loads(json_str)
                print(f"[ValidatorAgent] Successfully parsed JSON")
                return result
            else:
                print(f"[ValidatorAgent] ERROR: No JSON object found")
                return self._create_parsing_error_result("No JSON object found in response")
                
        except json.JSONDecodeError as e:
            print(f"[ValidatorAgent] JSON parse failed: {e}")
            return self._create_parsing_error_result(f"JSON parse failed: {str(e)}")
        except Exception as e:
            print(f"[ValidatorAgent] Parsing failed: {e}")
            return self._create_parsing_error_result(f"Parsing failed: {str(e)}")
    
    def _validate_result(self, result: Dict[str, Any], all_relations: list) -> Dict[str, Any]:
        """Validate and fix result structure"""
        # Check if already error
        if result.get('system_status') == 'failed':
            return result
        
        # Check required fields
        required_fields = ['top_level', 'final_relation', 'labelId', 'confidence', 'reason', 'evaluation_of_candidates']
        for field in required_fields:
            if field not in result:
                result[field] = ""
        
        # Get relation names from all_relations
        valid_relations = [rel_name for rel_name, _ in all_relations]
        
        # Validate final_relation
        final_relation = result.get('final_relation', '')
        if not final_relation:
            return self._create_error_result("Empty final_relation")
        
        # Check if final_relation is valid
        if final_relation not in valid_relations:
            print(f"[ValidatorAgent] WARNING: final_relation '{final_relation}' not in valid relations list")
            result['system_status'] = 'degraded'
        else:
            result['system_status'] = 'normal'
        
        # Get correct mapping from rl
        correct_top = rl.get_top(final_relation)
        correct_label_id = rl.get_label_id(final_relation)
        
        # Fix labelId if needed
        if correct_label_id != -1:
            result['labelId'] = correct_label_id
        
        # Validate confidence
        confidence = result.get('confidence', 0.5)
        if not isinstance(confidence, (int, float)) or confidence < 0 or confidence > 1:
            result['confidence'] = 0.5
        
        return result
    
    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        """Create error result"""
        return {
            "top_level": "ERROR",
            "final_relation": f"ERROR: {error_message[:100]}",
            "labelId": -1,
            "confidence": 0.0,
            "reason": error_message,
            "evaluation_of_candidates": "",
            "system_status": "failed"
        }
    
    def _create_parsing_error_result(self, error_message: str) -> Dict[str, Any]:
        """Create parsing error result"""
        return {
            "top_level": "ERROR",
            "final_relation": "ERROR: JSON Parse Failed",
            "labelId": -1,
            "confidence": 0.0,
            "reason": f"Failed to parse validator response: {error_message}",
            "evaluation_of_candidates": "",
            "system_status": "failed"
        }
    
    def _truncate(self, text: str, max_len: int) -> str:
        """Safely truncate text"""
        if not isinstance(text, str):
            return "No analysis available"
        if len(text) > max_len:
            return text[:max_len] + "..."
        return text