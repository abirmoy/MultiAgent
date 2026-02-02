# ./agents/validator_agent.py - HIERARCHICAL FIX
from typing import Dict, Any
import json
from agents.base_agent import BaseAgent
from config.relations import rl


class ValidatorAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "validator_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        """Validate and select final relation using HIERARCHICAL approach"""
        print(f"[ValidatorAgent] Validating and selecting final relation with hierarchical reasoning...")
        
        # Get candidate analysis
        candidate_analysis = state.agent_results.get('candidate', 'No candidates')
        
        # Show what we're working with
        print(f"[ValidatorAgent] Candidate analysis: {candidate_analysis[:100]}...")
        
        # HIERARCHICAL PROMPT - Option 2: Single prompt with hierarchy
        prompt = f"""
Determine the chemical relationship between "{state.entity1.entity}" and "{state.entity2.entity}".

IMPORTANT: FOLLOW THIS HIERARCHICAL DECISION PROCESS:

1. FIRST decide the BROAD CATEGORY (choose exactly one from these 6):
   - 包含 (Contains): One entity physically or conceptually contains the other
   - 组成与结构 (Composition/Structure): Relationships about what things are made of
   - 属性 (Properties/Attributes): Characteristics, intermediates, derivatives
   - 反应与转化 (Reactions/Transformations): Chemical reactions between entities
   - 共同组成物 (Common Components): Entities that appear together
   - 其他 (Others): Miscellaneous relationships

2. THEN choose the SPECIFIC RELATION within that category:

   IF you chose 包含 → Use: 包含 (labelId: 1)
   
   IF you chose 组成与结构 → Choose from:
      - 元素组成 (labelId: 3) - Elemental composition
      - 官能团归属 (labelId: 4) - Functional group attribution
      - 混合物组分 (labelId: 5) - Mixture component
      - 同种物质 (labelId: 41) - Same substance
      - 同类物质 (labelId: 46) - Similar substances
      - 同系物 (labelId: 48) - Homologues
   
   IF you chose 属性 → Choose from:
      - 中间体 (labelId: 7) - Intermediate
      - 衍生物 (labelId: 38) - Derivative
      - 参照物 (labelId: 40) - Reference material
      - 配位体 (labelId: 44) - Ligand
      - 烷基衍生物 (labelId: 49) - Alkyl derivative
      - 副产物 (labelId: 50) - Byproduct
   
   IF you chose 反应与转化 → Choose from:
      - 反应生成 (labelId: 9) - Product formation
      - 取代反应 (labelId: 10) - Substitution reaction
      - 加成反应 (labelId: 11) - Addition reaction
      - 消去反应 (labelId: 12) - Elimination reaction
      - 聚合反应 (labelId: 13) - Polymerization
      - 氧化反应 (labelId: 14) - Oxidation
      - 还原反应 (labelId: 15) - Reduction
      - 酯化反应 (labelId: 16) - Esterification
      - 水解反应 (labelId: 17) - Hydrolysis
      - 置换反应 (labelId: 39) - Displacement reaction (IMPORTANT!)
      - 复分解反应 (labelId: 43) - Double displacement
      - 分解反应 (labelId: 51) - Decomposition
      - 反应作用 (labelId: 18) - Reaction effect
      - 调控反应进程 (labelId: 21) - Reaction control
      - 副产物生成 (labelId: 32) - Byproduct formation
      - 官能团脱除 (labelId: 33) - Functional group removal
   
   IF you chose 共同组成物 → Choose from:
      - 共同反应物 (labelId: 19) - Common reactants
      - 共同组成物 (labelId: 20) - Common components
      - 共同产物 (labelId: 47) - Common products
   
   IF you chose 其他 → Choose from:
      - 影响 (labelId: 35) - Influence
      - 变化（有产物） (labelId: 36) - Change with product
      - 物理变化 (labelId: 45) - Physical change
      - 溶解 (labelId: 42) - Dissolution
      - 其他 (labelId: 34) - Miscellaneous

ANALYSIS CONTEXT:
Text snippet: {state.input_text[:250]}
Candidate suggestions from analysis: {candidate_analysis[:200]}

OUTPUT REQUIREMENTS:
1. You MUST output valid JSON
2. You MUST include ALL these fields:
   - top_level: The broad category you chose
   - final_relation: The specific relation you chose
   - labelId: The corresponding number (1-51)
   - confidence: 0.0 to 1.0
   - reason: Your reasoning based on the text

EXAMPLE CORRECT OUTPUT for displacement reaction:
{{
    "top_level": "反应与转化",
    "final_relation": "置换反应",
    "labelId": 39,
    "confidence": 0.85,
    "reason": "Text shows bicarbonate ions displace chloride ions, which is a displacement reaction"
}}

Return ONLY the JSON object, no additional text.
"""
        
        try:
            # Get response from LLM
            response = self.llm_client.generate_response(prompt, max_tokens=400, temperature=0.1)
            
            # DEBUG: Show raw response
            print(f"\n" + "="*70)
            print(f"[ValidatorAgent] DEBUG - RAW LLM RESPONSE:")
            print("="*70)
            print(f"Length: {len(response)} chars")
            print("-"*70)
            print(f"Content: {response}")
            print("="*70 + "\n")
            
            # Clean response
            cleaned = response.strip()
            cleaned = cleaned.replace("```json", "").replace("```", "").strip()
            
            # Parse JSON
            try:
                result = json.loads(cleaned)
            except json.JSONDecodeError:
                # Try to find JSON in response
                import re
                json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group(0))
                else:
                    print(f"[ValidatorAgent] ERROR: Cannot parse JSON from response")
                    print(f"[ValidatorAgent] Response was: {cleaned[:200]}...")
                    raise ValueError(f"Cannot parse JSON from response")
            
            # VALIDATE the response structure
            required_fields = ['top_level', 'final_relation', 'labelId', 'confidence', 'reason']
            for field in required_fields:
                if field not in result:
                    print(f"[ValidatorAgent] WARNING: Missing field '{field}' in response")
                    result[field] = self._get_default_value(field)
            
            # Validate labelId consistency
            label_id = result.get('labelId', -1)
            final_relation = result.get('final_relation', '')
            
            # Check if labelId matches the relation
            expected_relation = rl.get_relation(label_id)
            if expected_relation != "未知关系" and final_relation != expected_relation:
                print(f"[ValidatorAgent] WARNING: labelId {label_id} should map to '{expected_relation}', but got '{final_relation}'")
                # Try to fix by using the correct relation for this labelId
                if expected_relation != "未知关系":
                    result['final_relation'] = expected_relation
                    print(f"[ValidatorAgent] Fixed: Using '{expected_relation}' for labelId {label_id}")
            
            # Validate top-level consistency
            top_level = result.get('top_level', '')
            if top_level:
                expected_top = rl.get_top(final_relation)
                if expected_top != "未知" and top_level != expected_top:
                    print(f"[ValidatorAgent] WARNING: Relation '{final_relation}' should have top-level '{expected_top}', but got '{top_level}'")
                    # Fix top-level if we can
                    if expected_top != "未知":
                        result['top_level'] = expected_top
                        print(f"[ValidatorAgent] Fixed: Using top-level '{expected_top}' for relation '{final_relation}'")
            
            # Validate labelId range
            if not isinstance(label_id, int) or label_id < 1 or label_id > 51:
                print(f"[ValidatorAgent] ERROR: Invalid labelId {label_id}. Must be 1-51")
                # Try to get labelId from relation name
                correct_id = rl.get_label_id(final_relation)
                if correct_id != -1:
                    result['labelId'] = correct_id
                    print(f"[ValidatorAgent] Fixed: Using labelId {correct_id} for relation '{final_relation}'")
                else:
                    result['labelId'] = -1
                    result['system_status'] = 'degraded'
            
            # Set system status
            if result.get('labelId', -1) == -1 or result.get('final_relation', '').startswith('ERROR'):
                result['system_status'] = 'failed'
            else:
                result['system_status'] = 'normal'
            
            print(f"[ValidatorAgent] Final decision:")
            print(f"  Top-level: {result.get('top_level', 'N/A')}")
            print(f"  Specific: {result.get('final_relation', 'N/A')}")
            print(f"  LabelId: {result.get('labelId', -1)}")
            print(f"  Confidence: {result.get('confidence', 0.0)}")
            print(f"  System status: {result.get('system_status', 'unknown')}")
            
            return result
        
        except Exception as e:
            print(f"[ValidatorAgent] Error: {str(e)}")
            import traceback
            print(f"[ValidatorAgent] Traceback: {traceback.format_exc()[:100]}")
            
            return {
                "top_level": "ERROR",
                "final_relation": f"ERROR: {str(e)[:50]}",
                "labelId": -1,
                "confidence": 0.0,
                "reason": f"Validator error: {str(e)[:100]}",
                "system_status": "failed"
            }
    
    def _get_default_value(self, field: str):
        """Get default value for missing fields"""
        defaults = {
            'top_level': '未知关系',
            'final_relation': '未知关系',
            'labelId': -1,
            'confidence': 0.5,
            'reason': 'No reason provided by validator',
            'system_status': 'degraded'
        }
        return defaults.get(field, '')