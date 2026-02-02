# ./agents/syntactic_agent.py
from typing import Dict, Any
from agents.base_agent import BaseAgent


class SyntacticAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "syntactic_agent")
    
    def execute(self, state) -> str:
        """Analyze syntactic relations and return natural language description"""
        print(f"[SyntacticAgent] Analyzing syntactic relations between {state.entity1.entity} and {state.entity2.entity}...")
        
        prompt = f"""
        Analyze the SYNTACTIC (grammatical) relations between {state.entity1.entity} and {state.entity2.entity} in the text.
        
        Text: {state.input_text[:300]}
        
        Focus on:
        1. Grammatical roles: Which is subject? Which is object?
        2. Connecting words: What verbs, prepositions, or conjunctions connect them?
        3. Syntactic patterns: What is the sentence structure?
        4. Dependency relations: How are they grammatically connected?
        
        Provide your analysis in NATURAL LANGUAGE (not JSON). Use the following structure:
        
        GRAMMATICAL ROLES:
        - {state.entity1.entity}: [subject/object/complement/etc.]
        - {state.entity2.entity}: [subject/object/complement/etc.]
        
        CONNECTING WORDS:
        - Main verb: [verb]
        - Prepositions: [prepositions if any]
        - Conjunctions: [conjunctions if any]
        
        SYNTACTIC PATTERN:
        [Describe the syntactic pattern, e.g., "Subject-Verb-Object", "Entity1 reacts with Entity2", etc.]
        
        DEPENDENCY ANALYSIS:
        [Describe how the entities depend on each other grammatically]
        
        Return only the analysis in natural language, no JSON format.
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=400)
            print(f"[SyntacticAgent] Successfully generated syntactic analysis")
            return response  # Return natural language string
        except Exception as e:
            fallback = f"""GRAMMATICAL ROLES:
- {state.entity1.entity}: unknown
- {state.entity2.entity}: unknown

CONNECTING WORDS:
- Main verb: unknown
- Prepositions: none
- Conjunctions: none

SYNTACTIC PATTERN:
Unable to determine syntactic pattern

DEPENDENCY ANALYSIS:
Unable to analyze dependencies"""
            return self._handle_error(e, fallback)