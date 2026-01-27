from typing import Dict, Any
import json
from agents.base_agent import BaseAgent
from config.relations import rl


class CandidateAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "candidate_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        print(f"[CandidateAgent] Generating candidate relations...")
        
        # Get ALL 51 specific relations with their labelIds
        all_relations = []
        for label_id, relation_name in rl.rd.items():
            all_relations.append(f"{label_id}: {relation_name}")
        
        prompt = f"""
        Based on the text, select 3 candidate chemical relations between {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:400]}
        
        Available specific relations (with labelIds):
        {', '.join(all_relations[:50])}  # Show first 50
        
        Output JSON format:
        {{
            "candidate_relations": [
                {{"labelId": 9, "relation": "反应生成", "confidence": 0.9, "reason": "reason1"}},
                {{"labelId": 39, "relation": "置换反应", "confidence": 0.7, "reason": "reason2"}},
                {{"labelId": 19, "relation": "共同反应物", "confidence": 0.5, "reason": "reason3"}}
            ]
        }}
        
        IMPORTANT: Return the exact labelId numbers from the list above.
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=500)
            result = json.loads(response)
            return result
        except:
            # Fallback
            return {
                "candidate_relations": [
                    {"labelId": 9, "relation": "反应生成", "confidence": 0.8, "reason": "fallback"},
                    {"labelId": 39, "relation": "置换反应", "confidence": 0.6, "reason": "fallback"},
                    {"labelId": 19, "relation": "共同反应物", "confidence": 0.4, "reason": "fallback"}
                ]
            }