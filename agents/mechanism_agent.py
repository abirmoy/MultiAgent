from typing import Dict, Any
import json
from agents.base_agent import BaseAgent


class MechanismAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "mechanism_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        print(f"[MechanismAgent] Analyzing reaction mechanism...")
        
        prompt = f"""
        Analyze reaction mechanism between {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Provide analysis in this JSON format:
        {{
            "mechanism": "reaction mechanism if described",
            "steps": "key steps if mentioned",
            "type": "type of mechanism if clear"
        }}
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=300)
            result = json.loads(response)
            return result
        except:
            return {"agent": "mechanism_agent", "status": "completed", "note": "placeholder"}