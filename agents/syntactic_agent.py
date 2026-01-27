from typing import Dict, Any
import json
from agents.base_agent import BaseAgent


class SyntacticAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "syntactic_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        print(f"[SyntacticAgent] Analyzing syntactic relations...")
        
        prompt = f"""
        Analyze syntactic relations between {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Provide analysis in this JSON format:
        {{
            "grammatical_relations": "subject/object relations",
            "connecting_words": "verbs/prepositions connecting them",
            "syntactic_pattern": "syntactic pattern observed"
        }}
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=300)
            result = json.loads(response)
            return result
        except:
            return {"agent": "syntactic_agent", "status": "completed", "note": "placeholder"}