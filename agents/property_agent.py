# ./agents/property_agent.py
from typing import Dict, Any
from agents.base_agent import BaseAgent


class PropertyAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "property_agent")
    
    def execute(self, state) -> str:
        """Analyze chemical properties and return JSON string (not parsed)"""
        print(f"[PropertyAgent] Analyzing properties of {state.entity1.entity} and {state.entity2.entity}...")
        
        prompt = f"""
        Analyze the chemical properties of {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Provide analysis as a JSON ARRAY with exactly 2 elements:
        1. First element: properties of {state.entity1.entity}
        2. Second element: properties of {state.entity2.entity}
        
        Each element should be a JSON object with structure:
        {{
            "entity": "entity name",
            "chemical_properties": ["property1", "property2", ...],
            "physical_properties": ["property1", "property2", ...],
            "reactivity": "description",
            "functional_groups": ["group1", "group2", ...] if applicable
        }}
        
        Example output:
        [
            {{
                "entity": "H2",
                "chemical_properties": ["reducing agent", "flammable"],
                "physical_properties": ["gas", "colorless"],
                "reactivity": "highly reactive with oxygen",
                "functional_groups": []
            }},
            {{
                "entity": "O2",
                "chemical_properties": ["oxidizing agent", "supports combustion"],
                "physical_properties": ["gas", "colorless"],
                "reactivity": "reacts with reducing agents",
                "functional_groups": []
            }}
        ]
        
        Return ONLY the JSON array, no additional text.
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=500)
            print(f"[PropertyAgent] Successfully generated properties analysis")
            return response  # Return JSON string, not parsed 
        except Exception as e:
            # Return fallback JSON string
            fallback = f'''[
                {{
                    "entity": "{state.entity1.entity}",
                    "chemical_properties": ["unknown"],
                    "physical_properties": ["unknown"],
                    "reactivity": "unknown",
                    "functional_groups": []
                }},
                {{
                    "entity": "{state.entity2.entity}",
                    "chemical_properties": ["unknown"],
                    "physical_properties": ["unknown"],
                    "reactivity": "unknown",
                    "functional_groups": []
                }}
            ]'''
            return self._handle_error(e, fallback)