# ./agents/candidate_agent.py - ENHANCED
from typing import Dict, Any, List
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
        
        # Group relations by top-level for better organization
        relations_by_category = {}
        for label_id, relation_name in rl.rd.items():
            top_level = rl.get_top(relation_name)
            if top_level not in relations_by_category:
                relations_by_category[top_level] = []
            relations_by_category[top_level].append(f"{label_id}: {relation_name}")
        
        # Format relations display by category
        relations_display = ""
        for category, relations in relations_by_category.items():
            relations_display += f"\n{category}:\n"
            # Show first 5 relations per category to avoid overflow
            for rel in relations[:5]:
                relations_display += f"  - {rel}\n"
            if len(relations) > 5:
                relations_display += f"  ... and {len(relations)-5} more\n"
        
        prompt = f"""
Based on ALL analyses below, suggest 3-5 candidate chemical relations between {state.entity1.entity} and {state.entity2.entity}:

ORIGINAL TEXT: {state.input_text[:300]}

ANALYSES FROM OTHER AGENTS:
1. PROPERTY ANALYSIS: {truncate(property_analysis)}
2. SYNTACTIC ANALYSIS: {truncate(syntactic_analysis)}
3. CONTEXT ANALYSIS: {truncate(context_analysis)}
4. MECHANISM ANALYSIS: {truncate(mechanism_analysis)}

AVAILABLE RELATIONS (organized by category):{relations_display}

KEY QUESTIONS TO CONSIDER:
1. Does one contain the other? → Consider "包含"
2. Are they reacting chemically? → Consider "反应与转化" category
3. Are they mentioned together as co-occurring? → Consider "共同组成物" category  
4. Is this about composition/structure? → Consider "组成与结构" category
5. Is this about properties/characteristics? → Consider "属性" category

INSTRUCTIONS:
1. Output in NATURAL LANGUAGE LIST FORMAT (not JSON)
2. List 3-5 candidate relations
3. For each candidate, provide:
   - The relation name (Chinese ONLY)
   - The labelId number in parentheses: (labelId: X)
   - Confidence score (0.0-1.0)
   - Brief evidence from the analyses

FOCUS ON THESE COMMON RELATIONS BASED ON YOUR ANALYSIS:
- For displacement reactions (ion replacement): 置换反应 (labelId: 39)
- For product formation: 反应生成 (labelId: 9)  
- For common reactants: 共同反应物 (labelId: 19)
- For containment: 包含 (labelId: 1)
- For composition: 元素组成 (labelId: 3)

Return only the list, no additional text.
"""
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=600)
            print(f"[CandidateAgent] Successfully generated candidate relations")
            
            # Clean up the response
            cleaned_response = self._clean_candidate_response(response)
            return cleaned_response
        
        except Exception as e:
            error_msg = f"""CANDIDATE RELATIONS:

1. ERROR: Candidate generation failed (labelId: -1)
   Confidence: 0.0
   Evidence: System error: {str(e)[:50]}

2. ERROR: Candidate generation failed (labelId: -1)
   Confidence: 0.0
   Evidence: System error: {str(e)[:50]}

3. ERROR: Candidate generation failed (labelId: -1)
   Confidence: 0.0
   Evidence: System error: {str(e)[:50]}"""
            
            return self._handle_error(e, error_msg)
    
    def _clean_candidate_response(self, response: str) -> str:
        """Clean up candidate response to ensure proper format"""
        # Remove double parentheses
        response = re.sub(r'\(\(labelId:', '(labelId:', response)
        response = re.sub(r'\)\)', ')', response)
        
        # Remove English text in parentheses
        response = re.sub(r'\([A-Za-z\s]+\)\s*\(labelId:', r'(labelId:', response)
        
        # Ensure proper numbering
        lines = response.split('\n')
        cleaned_lines = []
        candidate_num = 1
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # If line starts with a number or bullet, keep it
            if re.match(r'^\d+\.', line) or re.match(r'^[-•*]', line):
                # Renumber if needed
                if re.match(r'^\d+\.', line):
                    line = re.sub(r'^\d+\.', f'{candidate_num}.', line)
                    candidate_num += 1
                cleaned_lines.append(line)
            elif line.lower().startswith('candidate'):
                # Handle "Candidate X:" format
                line = re.sub(r'^[Cc]andidate\s+\d+[:.]\s*', f'{candidate_num}. ', line)
                candidate_num += 1
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def extract_candidate_relations(self, response: str) -> List[str]:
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
        
        return candidates[:5]