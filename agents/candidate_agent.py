# ./agents/candidate_agent.py
from typing import Dict, Any
import re
from agents.base_agent import BaseAgent
from config.relations import rl


class CandidateAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "candidate_agent")
    
    def execute(self, state) -> str:
        """Generate candidate relations based on ALL agent analyses"""
        print(f"[CandidateAgent] Generating candidate relations...")
        
        # Get other agent results
        property_analysis = state.agent_results.get('property', 'ERROR: No property analysis')
        syntactic_analysis = state.agent_results.get('syntactic', 'ERROR: No syntactic analysis')
        context_analysis = state.agent_results.get('context', 'ERROR: No context analysis')
        mechanism_analysis = state.agent_results.get('mechanism', 'ERROR: No mechanism analysis')
        
        # Truncate long analyses to avoid token limits
        def truncate(text, max_len=200):
            return text[:max_len] + "..." if len(text) > max_len else text
        
        # Get ALL 51 specific relations with their labelIds
        all_relations = []
        for label_id, relation_name in rl.rd.items():
            all_relations.append(f"{label_id}: {relation_name}")
        
        # Take first 30 relations to avoid token overflow
        relations_display = "\n".join(all_relations[:30])
        
        prompt = f"""
        Based on ALL analyses below, select 3 candidate chemical relations between {state.entity1.entity} and {state.entity2.entity}:
        
        ORIGINAL TEXT: {state.input_text[:300]}
        
        ANALYSES FROM OTHER AGENTS:
        1. PROPERTY ANALYSIS: {truncate(property_analysis)}
        2. SYNTACTIC ANALYSIS: {truncate(syntactic_analysis)}
        3. CONTEXT ANALYSIS: {truncate(context_analysis)}
        4. MECHANISM ANALYSIS: {truncate(mechanism_analysis)}
        
        AVAILABLE SPECIFIC RELATIONS (first 30 of 51 total):
        {relations_display}
        
        INSTRUCTIONS:
        1. Output in NATURAL LANGUAGE LIST FORMAT (not JSON)
        2. List exactly 3 candidate relations
        3. For each candidate, provide:
           - The relation name (Chinese ONLY, no English)
           - The labelId number
           - Confidence score (0.0-1.0)
           - Evidence/reason from the analyses above
        
        OUTPUT FORMAT EXAMPLE:
        CANDIDATE RELATIONS:
        
        1. 包含 (labelId: 1)
           Confidence: 0.8
           Evidence: Text shows entity1 contains entity2
        
        2. 反应生成 (labelId: 9)
           Confidence: 0.7
           Evidence: Mechanism analysis suggests product formation
        
        3. 元素组成 (labelId: 3)
           Confidence: 0.6
           Evidence: Property analysis shows compositional relationship
        
        IMPORTANT RULES:
        - Use ONLY Chinese relation names from the list above
        - NO English translations in parentheses
        - Format exactly as shown above
        - Return only the list, no additional text
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=600)
            print(f"[CandidateAgent] Successfully generated candidate relations")
            
            # Clean up the response to ensure correct format
            cleaned_response = self._clean_candidate_response(response)
            return cleaned_response
        
        except Exception as e:
            error_msg = f"""CANDIDATE RELATIONS:

1. [ERROR: Candidate generation failed] (labelId: -1)
   Confidence: 0.0
   Evidence: System error: {str(e)[:50]}

2. [ERROR: Candidate generation failed] (labelId: -1)
   Confidence: 0.0
   Evidence: System error: {str(e)[:50]}

3. [ERROR: Candidate generation failed] (labelId: -1)
   Confidence: 0.0
   Evidence: System error: {str(e)[:50]}"""
            
            return self._handle_error(e, error_msg)
    
    def _clean_candidate_response(self, response: str) -> str:
        """Clean up candidate response to ensure proper format"""
        # Remove common English translations
        english_translations = [
            "(Contains)", "(Reaction Generation)", "(Component of Compound)",
            "(Element Composition)", "(Property)", "(Reaction and Transformation)",
            "(Common Component)", "(Others)", "(Structure and Composition)",
            "(Attribute)", "(Mixture Component)", "(Intermediate)",
            "(Derivative)", "(Reference)", "(Same Substance)"
        ]
        
        cleaned = response
        for eng in english_translations:
            cleaned = cleaned.replace(eng, "")
        
        # Ensure proper format
        lines = cleaned.split('\n')
        formatted_lines = []
        
        for line in lines:
            # Fix labelId formatting
            line = re.sub(r'labelId\s*:\s*(\d+)', r'(labelId: \1)', line)
            # Ensure confidence format
            line = re.sub(r'Confidence\s*:\s*(\d+\.?\d*)', r'Confidence: \1', line)
            formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def extract_candidate_relations(self, response: str):
        """Extract candidate relation names from response text"""
        candidates = []
        lines = response.split('\n')
        
        for line in lines:
            # Match patterns like "1. 关系名 (labelId: X)" or "1. 关系名"
            match = re.search(r'\d+\.\s+([^\s(]+)(?:\s+\(labelId:\s*(\d+)\))?', line.strip())
            if match:
                rel_name = match.group(1)
                # Skip error markers
                if not rel_name.startswith('[ERROR') and not rel_name.startswith('ERROR'):
                    candidates.append(rel_name)
        
        return candidates[:3]  # Return max 3 candidates