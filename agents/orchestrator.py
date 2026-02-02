# ./agents/orchestrator.py
import json
import re
from typing import Dict
import traceback


class MultiAgentOrchestrator:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.agents = self._initialize_agents()
    
    def _initialize_agents(self) -> Dict:
        """Initialize all agents."""
        agents = {}
        
        try:
            from agents.property_agent import PropertyAgent
            from agents.syntactic_agent import SyntacticAgent
            from agents.context_agent import ContextAgent
            from agents.mechanism_agent import MechanismAgent
            from agents.candidate_agent import CandidateAgent
            from agents.validator_agent import ValidatorAgent
            
            agents['property'] = PropertyAgent(self.llm_client)
            agents['syntactic'] = SyntacticAgent(self.llm_client)
            agents['context'] = ContextAgent(self.llm_client)
            agents['mechanism'] = MechanismAgent(self.llm_client)
            agents['candidate'] = CandidateAgent(self.llm_client)
            agents['validator'] = ValidatorAgent(self.llm_client)
            
            print(f"[Orchestrator] Initialized {len(agents)} agents")
            
        except ImportError as e:
            print(f"[WARNING] Could not initialize all agents: {e}")
            print(f"[WARNING] Traceback: {traceback.format_exc()[:200]}...")
        
        return agents
    
    def process(self, state):
        """Execute all agents in sequence with proper error handling."""
        print(f"[Orchestrator] Starting multi-agent processing...")
        
        if not self.agents:
            print("[Orchestrator] No agents available, using fallback")
            return self._fallback_process(state)
        
        # Initialize agent_results (will store strings for most agents)
        state.agent_results = {}
        
        # Execute each agent (except validator first)
        agent_order = ['property', 'syntactic', 'context', 'mechanism', 'candidate']
        for agent_name in agent_order:
            if agent_name in self.agents:
                print(f"[Orchestrator] Executing {agent_name} agent...")
                try:
                    agent = self.agents[agent_name]
                    result = agent.execute(state)
                    state.agent_results[agent_name] = result
                    
                    # Check for errors in result
                    if self._has_error_indicator(result):
                        print(f"[Orchestrator] {agent_name} completed with ERROR indicators")
                    else:
                        print(f"[Orchestrator] {agent_name} completed successfully")
                    
                    print(f"[Orchestrator] {agent_name} output length: {len(str(result))}")
                    
                except Exception as e:
                    print(f"[Orchestrator] Agent {agent_name} failed: {e}")
                    print(f"[Orchestrator] Traceback: {traceback.format_exc()[:200]}...")
                    state.agent_results[agent_name] = f"ERROR: Agent execution failed - {str(e)[:100]}"
        
        # Finally execute validator (needs all previous results)
        if 'validator' in self.agents:
            print(f"[Orchestrator] Executing validator agent with all analyses...")
            try:
                validator = self.agents['validator']
                result = validator.execute(state)
                state.agent_results['validator'] = result
                print(f"[Orchestrator] validator completed")
                
                # EXTRACT FINAL RESULTS FROM VALIDATOR - UPDATED FOR HIERARCHICAL OUTPUT
                if isinstance(result, dict):
                    # NEW: Get top_level from validator (not final_relation)
                    state.final_relation = result.get('top_level', 'ERROR: No top level')
                    state.specific_relation = result.get('final_relation', 'ERROR: No specific relation')
                    state.label_id = result.get('labelId', -1)
                    state.confidence = result.get('confidence', 0.0)
                    state.system_status = result.get('system_status', 'unknown')
                    
                    # Log the results
                    print(f"[Orchestrator] Validator returned:")
                    print(f"  - Top-level: {state.final_relation}")
                    print(f"  - Specific: {state.specific_relation}")
                    print(f"  - LabelId: {state.label_id}")
                    print(f"  - Confidence: {state.confidence}")
                    
                    # Log system status
                    system_status = result.get('system_status', 'unknown')
                    if system_status in ['degraded', 'failed']:
                        print(f"[Orchestrator] WARNING: System status: {system_status}")
                    
                    # Log agent issues if any
                    agent_issues = result.get('agent_issues', {})
                    for agent, status in agent_issues.items():
                        if status != 'OK' and 'not evaluated' not in status:
                            print(f"[Orchestrator] Agent issue: {agent} - {status}")
            
            except Exception as e:
                print(f"[Orchestrator] Validator agent failed: {e}")
                print(f"[Orchestrator] Traceback: {traceback.format_exc()[:200]}...")
                state.agent_results['validator'] = {"error": str(e)}
                state.final_relation = "ERROR: Validator failed"
                state.specific_relation = "ERROR: Validator failed"
                state.label_id = -1
                state.confidence = 0.0
                state.system_status = "failed"
        
        # Get candidates if available using improved extraction
        if 'candidate' in state.agent_results:
            cand_result = state.agent_results['candidate']
            if isinstance(cand_result, str):
                # Use CandidateAgent's extraction method if available
                if hasattr(self.agents['candidate'], 'extract_candidate_relations'):
                    candidates = self.agents['candidate'].extract_candidate_relations(cand_result)
                else:
                    # Fallback extraction
                    candidates = self._extract_candidates_fallback(cand_result)
                state.relation_candidates = candidates
                print(f"[Orchestrator] Extracted {len(candidates)} candidate relations")
        
        # Check if we have valid results - SIMPLIFIED LOGIC
        has_valid_result = (
            hasattr(state, 'final_relation') and 
            state.final_relation and 
            not state.final_relation.startswith('ERROR') and
            hasattr(state, 'specific_relation') and
            state.specific_relation and
            not state.specific_relation.startswith('ERROR') and
            hasattr(state, 'label_id') and
            state.label_id != -1
        )
        
        if not has_valid_result:
            print(f"[Orchestrator] Invalid results detected:")
            print(f"  final_relation: {getattr(state, 'final_relation', 'NOT SET')}")
            print(f"  specific_relation: {getattr(state, 'specific_relation', 'NOT SET')}")
            print(f"  label_id: {getattr(state, 'label_id', 'NOT SET')}")
            print(f"  system_status: {getattr(state, 'system_status', 'NOT SET')}")
            print("[Orchestrator] Using fallback processing")
            return self._fallback_process(state)
        
        print(f"[Orchestrator] Processing complete.")
        print(f"[Orchestrator] System status: {getattr(state, 'system_status', 'normal')}")
        print(f"[Orchestrator] Top-level: {state.final_relation}")
        print(f"[Orchestrator] Specific: {state.specific_relation}")
        print(f"[Orchestrator] LabelId: {state.label_id}")
        print(f"[Orchestrator] Confidence: {state.confidence}")
        return state
    
    def _has_error_indicator(self, text: str) -> bool:
        """Check if text contains error indicators"""
        if not isinstance(text, str):
            return False
        error_indicators = ['ERROR:', '[ERROR', 'failed', 'exception', 'traceback', '系统错误']
        text_lower = text.lower()
        return any(indicator.lower() in text_lower for indicator in error_indicators)
    
    def _extract_candidates_fallback(self, text: str):
        """Fallback candidate extraction - handles various formats"""
        candidates = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Match patterns:
            # 1. "1. 关系名 (labelId: X)"
            # 2. "1. 关系名"
            # 3. "关系名 (labelId: X)"
            
            # Remove leading numbers and dots
            line_clean = re.sub(r'^\d+\.\s*', '', line)
            
            # Extract relation name (everything before " (labelId:" or end of line)
            match = re.match(r'^([^(]+?)(?:\s*\(labelId:\s*\d+\))?', line_clean)
            if match:
                rel_name = match.group(1).strip()
                
                # Skip error markers and empty names
                if (rel_name and 
                    not rel_name.startswith('[') and 
                    not rel_name.startswith('ERROR') and
                    not rel_name[0].isdigit() and
                    len(rel_name) > 1):
                    
                    candidates.append(rel_name)
        
        return candidates[:3]
    
    def _fallback_process(self, state):
        """Fallback processing when agents don't work - don't override good results"""
        print("[Orchestrator] Using fallback processing")
        
        # Check if we already have some valid results from validator
        if (hasattr(state, 'final_relation') and 
            state.final_relation and 
            not state.final_relation.startswith('ERROR') and
            hasattr(state, 'label_id') and 
            state.label_id != -1):
            
            print(f"[Orchestrator] Keeping existing results: {state.final_relation}")
            return state
        
        try:
            prompt = f"""
            What is the chemical relation between {state.entity1.entity} and {state.entity2.entity}?
            
            Text: {state.input_text[:500]}
            
            Choose from: 包含, 组成与结构, 属性, 反应与转化, 共同组成物, 其他
            
            Output simple JSON: {{
                "labelId": 9,
                "relation": "反应生成",
                "top_level": "反应与转化"
            }}
            """
            
            response = self.llm_client.generate_response(prompt, max_tokens=150)
            response = response.replace("```json", "").replace("```", "").strip()
            
            # Simple JSON extraction
            import re
            label_match = re.search(r'"labelId"\s*:\s*(\d+)', response)
            relation_match = re.search(r'"relation"\s*:\s*"([^"]+)"', response)
            top_match = re.search(r'"top_level"\s*:\s*"([^"]+)"', response)
            
            if label_match and relation_match:
                state.label_id = int(label_match.group(1))
                state.specific_relation = relation_match.group(1)
                state.final_relation = top_match.group(1) if top_match else "未知关系"
                state.confidence = 0.3  # Low confidence for fallback
                state.system_status = "fallback"
                print(f"[Orchestrator] Fallback successful: {state.specific_relation}")
            else:
                state.final_relation = "ERROR: Fallback parse failed"
                state.specific_relation = "ERROR: Fallback parse failed"
                state.label_id = -1
                state.confidence = 0.0
                state.system_status = "failed"
                print(f"[Orchestrator] Fallback parse failed")
        
        except Exception as e:
            print(f"[Orchestrator] Fallback failed: {e}")
            if not hasattr(state, 'final_relation'):
                state.final_relation = "ERROR: System failure"
                state.specific_relation = "ERROR: System failure"
                state.label_id = -1
                state.confidence = 0.0
                state.system_status = "failed"
        
        return state