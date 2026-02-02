# ./agents/context_agent.py
from typing import Dict, Any
from agents.base_agent import BaseAgent


class ContextAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "context_agent")
    
    def execute(self, state) -> str:
        """Analyze reaction context and return natural language description"""
        print(f"[ContextAgent] Analyzing reaction context for {state.entity1.entity} and {state.entity2.entity}...")
        
        prompt = f"""
        Analyze the REACTION CONTEXT involving {state.entity1.entity} and {state.entity2.entity}:
        
        Text: {state.input_text[:300]}
        
        Focus on:
        1. Reaction conditions: Temperature, pressure, catalysts, solvents mentioned
        2. Experimental setup: Laboratory or industrial context
        3. Timeframe: Reaction time or sequence if mentioned
        4. Purpose: Why is this reaction happening? (synthesis, analysis, etc.)
        5. Scale: Small-scale lab or large-scale production
        
        Provide your analysis in NATURAL LANGUAGE (not JSON). Use the following structure:
        
        REACTION CONDITIONS:
        - Temperature: [if mentioned]
        - Pressure: [if mentioned]
        - Catalysts: [if mentioned]
        - Solvents: [if mentioned]
        - Other conditions: [any other relevant conditions]
        
        EXPERIMENTAL CONTEXT:
        [Describe the experimental or industrial context]
        
        REACTION PURPOSE:
        [Why is this reaction occurring? What is the goal?]
        
        TEMPORAL ASPECTS:
        [Any mention of reaction time, sequence, or timing]
        
        Return only the analysis in natural language, no JSON format.
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=400)
            print(f"[ContextAgent] Successfully generated context analysis")
            return response  # Return natural language string
        except Exception as e:
            fallback = f"""REACTION CONDITIONS:
- Temperature: not specified
- Pressure: not specified
- Catalysts: none mentioned
- Solvents: none mentioned
- Other conditions: unknown

EXPERIMENTAL CONTEXT:
Context not specified in text

REACTION PURPOSE:
Purpose not clear from text

TEMPORAL ASPECTS:
No temporal information provided"""
            return self._handle_error(e, fallback)