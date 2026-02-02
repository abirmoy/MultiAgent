# ./agents/validator_agent.py
from typing import Dict, Any
import json
import re
from agents.base_agent import BaseAgent
from config.relations import rl


class ValidatorAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "validator_agent")
    
    def execute(self, state) -> Dict[str, Any]:
        """Validate and select final relation - ONLY agent that parses JSON"""
        print(f"[ValidatorAgent] Validating and selecting final relation...")
        
        # Get ALL agent results
        property_analysis = state.agent_results.get('property', 'ERROR: No property analysis')
        syntactic_analysis = state.agent_results.get('syntactic', 'ERROR: No syntactic analysis')
        context_analysis = state.agent_results.get('context', 'ERROR: No context analysis')
        mechanism_analysis = state.agent_results.get('mechanism', 'ERROR: No mechanism analysis')
        candidate_analysis = state.agent_results.get('candidate', 'ERROR: No candidate analysis')
        
        # Check if any agent failed
        error_agents = []
        for agent_name, analysis in [
            ('property', property_analysis),
            ('syntactic', syntactic_analysis),
            ('context', context_analysis),
            ('mechanism', mechanism_analysis),
            ('candidate', candidate_analysis)
        ]:
            if 'ERROR:' in str(analysis):
                error_agents.append(agent_name)
        
        if error_agents:
            print(f"[ValidatorAgent] Warning: These agents failed: {error_agents}")
        
        prompt = f"""
        Select the FINAL most accurate chemical relation between {state.entity1.entity} and {state.entity2.entity}:
        
        ORIGINAL TEXT: {state.input_text[:300]}
        
        ALL AGENT ANALYSES:
        1. PROPERTY ANALYSIS: {property_analysis[:300]}
        2. SYNTACTIC ANALYSIS: {syntactic_analysis[:300]}
        3. CONTEXT ANALYSIS: {context_analysis[:300]}
        4. MECHANISM ANALYSIS: {mechanism_analysis[:300]}
        5. CANDIDATE RELATIONS: {candidate_analysis[:400]}
        
        INSTRUCTIONS:
        1. Review ALL analyses above
        2. Consider the evidence from each agent
        3. Select ONE final specific relation from the candidate list
        4. Provide confidence score (0.0-1.0)
        5. Explain your reasoning based on the evidence
        6. If analyses contain errors or inconsistencies, note them
        
        OUTPUT FORMAT (JSON ONLY):
        {{
            "labelId": [number or -1 if uncertain],
            "final_relation": "[Must be Chinese relation name or 'ERROR: description' but cannot be empty]",
            "confidence": [0.XX],
            "reason": "[Your reasoning including any issues with agent analyses]",
            "top_level": "[Top-level category or 'ERROR']",
            "agent_issues": {{
                "property_agent": "[OK or issue]",
                "syntactic_agent": "[OK or issue]",
                "context_agent": "[OK or issue]",
                "mechanism_agent": "[OK or issue]",
                "candidate_agent": "[OK or issue]"
            }},
            "system_status": "normal" or "degraded"
        }}
        
        Return ONLY the JSON object, no additional text.
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=500)
            print(f"[ValidatorAgent] LLM response received, length: {len(response)}")
            
            # Parse JSON with robust error handling
            result = self._parse_json_response(response)
            
            # Validate and enhance the result
            result = self._validate_result(result, state)
            
            return result
        
        except Exception as e:
            print(f"[ValidatorAgent] Critical error: {e}")
            return self._create_error_fallback(str(e), error_agents)
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Robust JSON parsing with multiple fallback strategies"""
        cleaned = response.strip()
        
        # Strategy 1: Direct JSON parse
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        
        # Strategy 2: Remove markdown code blocks
        cleaned = re.sub(r'```json\s*|\s*```', '', cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        
        # Strategy 3: Extract JSON from text
        json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
        
        # Strategy 4: Try to fix common JSON issues
        fixed = cleaned.replace("'", '"')  # Single quotes to double quotes
        fixed = re.sub(r',\s*}', '}', fixed)  # Remove trailing commas
        fixed = re.sub(r',\s*]', ']', fixed)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError as e:
            print(f"[ValidatorAgent] All JSON parsing strategies failed: {e}")
            raise ValueError(f"Cannot parse JSON from response: {cleaned[:100]}...")
    
    def _validate_result(self, result: Dict[str, Any], state) -> Dict[str, Any]:
        """Validate and enhance the parsed result"""
        validated = result.copy()
        
        # Ensure required fields
        if 'labelId' not in validated:
            validated['labelId'] = -1
        if 'final_relation' not in validated:
            validated['final_relation'] = 'ERROR: No relation determined'
        if 'confidence' not in validated:
            validated['confidence'] = 0.0
        if 'reason' not in validated:
            validated['reason'] = 'No reasoning provided'
        
        # Get top-level category if relation is valid
        final_rel = validated['final_relation']
        if not final_rel.startswith('ERROR:'):
            top_level = rl.get_top(final_rel)
            validated['top_level'] = top_level if top_level != '未知' else 'ERROR: Invalid relation'
        else:
            validated['top_level'] = 'ERROR'
        
        # Ensure agent_issues field
        if 'agent_issues' not in validated:
            validated['agent_issues'] = {
                'property_agent': 'not evaluated',
                'syntactic_agent': 'not evaluated',
                'context_agent': 'not evaluated',
                'mechanism_agent': 'not evaluated',
                'candidate_agent': 'not evaluated'
            }
        
        # Set system status
        if 'ERROR:' in final_rel or validated['confidence'] < 0.3:
            validated['system_status'] = 'degraded'
        else:
            validated['system_status'] = 'normal'
        
        return validated
    
    def _create_error_fallback(self, error_msg: str, error_agents: list) -> Dict[str, Any]:
        """Create informative error fallback"""
        return {
            "labelId": -1,
            "final_relation": f"ERROR: Validation failed - {error_msg[:50]}",
            "confidence": 0.0,
            "reason": f"System error in validator agent. Failed agents: {error_agents}",
            "top_level": "ERROR",
            "agent_issues": {
                "property_agent": "unknown",
                "syntactic_agent": "unknown",
                "context_agent": "unknown",
                "mechanism_agent": "unknown",
                "candidate_agent": "unknown"
            },
            "system_status": "failed",
            "error_details": error_msg[:200]
        }