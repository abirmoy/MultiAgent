from typing import Dict, Any
import json
from agents.base_agent import BaseAgent
from config.relations import rl


class ValidatorAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "validator_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        print(f"[ValidatorAgent] Validating and selecting final relation...")
        
        # Get candidates from previous agents
        candidates = []
        if hasattr(state, 'agent_results') and 'candidate' in state.agent_results:
            cand_result = state.agent_results['candidate']
            if isinstance(cand_result, dict) and 'candidate_relations' in cand_result:
                candidates = cand_result['candidate_relations']
        
        prompt = f"""
        Select the FINAL most accurate chemical relation between {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Candidates: {json.dumps(candidates, ensure_ascii=False)}
        
        Output JSON format with labelId:
        {{
            "labelId": 9,
            "final_relation": "反应生成",
            "confidence": 0.95,
            "reason": "选择理由",
            "top_level": "反应与转化"
        }}
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=300)
            result = json.loads(response)
            # Get top-level from the specific relation
            if 'final_relation' in result:
                specific_relation = result['final_relation']
                top_level = rl.get_top(specific_relation)
                result['top_level'] = top_level
            return result
        except:
            # Use first candidate as fallback
            if candidates:
                first = candidates[0]
                label_id = first.get('labelId', 9)
                relation = first.get('relation', '反应生成')
                top_level = rl.get_top(relation)
                return {
                    "labelId": label_id,
                    "final_relation": relation,
                    "confidence": 0.7,
                    "reason": "fallback selection",
                    "top_level": top_level
                }
            else:
                return {
                    "labelId": 9,
                    "final_relation": "反应生成",
                    "confidence": 0.5,
                    "reason": "default fallback",
                    "top_level": "反应与转化"
                }