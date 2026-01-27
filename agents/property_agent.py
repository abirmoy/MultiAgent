from typing import Dict, Any
import json
from agents.base_agent import BaseAgent


class PropertyAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "property_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        print(f"[PropertyAgent] Analyzing properties...")
        
        prompt = f"""
        Analyze the chemical properties of {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Provide analysis in this JSON format:
        {{
            "entity1_properties": "chemical properties of {state.entity1.entity}",
            "entity2_properties": "chemical properties of {state.entity2.entity}",
            "comparison": "how their properties relate"
        }}
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=300)
            result = json.loads(response)
            return result
        except:
            return {"agent": "property_agent", "status": "completed", "note": "placeholder"}