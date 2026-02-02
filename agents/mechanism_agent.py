# ./agents/mechanism_agent.py
from typing import Dict, Any
from agents.base_agent import BaseAgent


class MechanismAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "mechanism_agent")
    
    def execute(self, state) -> str:
        """Analyze reaction mechanism and return natural language description"""
        print(f"[MechanismAgent] Analyzing reaction mechanism between {state.entity1.entity} and {state.entity2.entity}...")
        
        prompt = f"""
        Analyze the REACTION MECHANISM between {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Focus on:
        1. Mechanism type: What type of reaction mechanism is described or implied?
        2. Key steps: What are the important steps in the mechanism?
        3. Intermediate species: Are any intermediates mentioned?
        4. Rate-determining step: Is there indication of which step is slowest?
        5. Catalytic cycle: If catalysts are involved, describe the cycle
        
        Provide your analysis in NATURAL LANGUAGE (not JSON). Use the following structure:
        
        MECHANISM TYPE:
        [e.g., Nucleophilic substitution, Electrophilic addition, Free radical, etc.]
        
        KEY STEPS:
        1. [First step]
        2. [Second step]
        3. [etc.]
        
        INTERMEDIATE SPECIES:
        - [Intermediate 1 if mentioned]
        - [Intermediate 2 if mentioned]
        
        RATE ASPECTS:
        [Any mention of reaction rate, slow steps, or kinetics]
        
        CATALYTIC ELEMENTS:
        [If catalysis is involved, describe the catalytic mechanism]
        
        Return only the analysis in natural language, no JSON format.
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=400)
            print(f"[MechanismAgent] Successfully generated mechanism analysis")
            return response  # Return natural language string
        except Exception as e:
            fallback = f"""MECHANISM TYPE:
Unable to determine mechanism type from text

KEY STEPS:
No specific reaction steps described

INTERMEDIATE SPECIES:
No intermediates mentioned

RATE ASPECTS:
No kinetic information provided

CATALYTIC ELEMENTS:
No catalysis described"""
            return self._handle_error(e, fallback)