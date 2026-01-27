from typing import Dict, Any
import json
from agents.base_agent import BaseAgent


class ContextAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "context_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        print(f"[ContextAgent] Analyzing reaction context...")
        
        prompt = f"""
        Analyze reaction context involving {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Provide analysis in this JSON format:
        {{
            "reaction_context": "context of chemical reaction",
            "roles": "roles of each entity",
            "conditions": "reaction conditions if mentioned"
        }}
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=300)
            result = json.loads(response)
            return result
        except:
            return {"agent": "context_agent", "status": "completed", "note": "placeholder"}