# ./agents/orchestrator.py - CORRECTED
import traceback
from typing import Dict
from config.relations import rl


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
            print(f"[Orchestrator] WARNING: Could not initialize all agents: {e}")
            print(f"[Orchestrator] Traceback: {traceback.format_exc()[:200]}...")
        
        return agents
    
    def process(self, state):
        """Execute all agents in correct order - NO PARSING"""
        print(f"[Orchestrator] Starting multi-agent processing...")
        
        if not self.agents:
            print("[Orchestrator] No agents available, using fallback")
            return self._fallback_process(state)
        
        # Initialize agent_results
        state.agent_results = {}
        
        # Execute each agent (in order)
        agent_order = ['property', 'syntactic', 'context', 'mechanism', 'candidate', 'validator']
        
        for agent_name in agent_order:
            if agent_name in self.agents:
                print(f"\n[Orchestrator] Executing {agent_name} agent...")
                try:
                    agent = self.agents[agent_name]
                    result = agent.execute(state)
                    state.agent_results[agent_name] = result
                    
                    # Log output size
                    print(f"[Orchestrator] {agent_name} output length: {len(str(result))}")
                    
                    # For candidate agent, show preview
                    if agent_name == 'candidate':
                        print(f"[Orchestrator] Candidate output preview: {str(result)[:200]}...")
                    
                except Exception as e:
                    error_msg = f"Agent {agent_name} failed: {str(e)[:100]}"
                    print(f"[Orchestrator] ERROR: {error_msg}")
                    state.agent_results[agent_name] = f"ERROR: {error_msg}"
        
        # Extract final results from validator - CORRECTED VERSION
        if 'validator' in state.agent_results:
            validator_result = state.agent_results['validator']
            
            if isinstance(validator_result, dict):
                # CRITICAL FIX: Correctly separate top-level vs specific relations
                # 1. final_relation should be the TOP-LEVEL category
                # 2. specific_relation should be the specific relation chosen
                # 3. If validator didn't provide top_level, calculate it from specific relation
                
                specific_relation = validator_result.get('final_relation', '未知关系')
                
                # Get top_level from validator result, or calculate it
                top_level = validator_result.get('top_level')
                if not top_level or top_level == '':
                    # Calculate top-level from specific relation using rl
                    top_level = rl.get_top(specific_relation)
                    print(f"[Orchestrator] Calculated top_level from specific relation: {top_level}")
                
                # Set the fields correctly
                state.final_relation = top_level  # This should be top-level category
                state.specific_relation = specific_relation  # This should be specific relation
                state.label_id = validator_result.get('labelId', -1)
                state.confidence = validator_result.get('confidence', 0.0)
                state.system_status = validator_result.get('system_status', 'unknown')
                
                print(f"\n[Orchestrator] Final results from validator:")
                print(f"  Top-level: {state.final_relation}")
                print(f"  Specific: {state.specific_relation}")
                print(f"  LabelId: {state.label_id}")
                print(f"  Confidence: {state.confidence}")
                print(f"  Status: {state.system_status}")
                
                # Debug info to verify
                print(f"[Orchestrator] Validator output keys: {list(validator_result.keys())}")
                print(f"[Orchestrator] Validator top_level field: '{validator_result.get('top_level', 'NOT FOUND')}'")
                print(f"[Orchestrator] Validator final_relation field: '{specific_relation}'")
                
            else:
                print(f"[Orchestrator] WARNING: Validator returned non-dict result: {type(validator_result)}")
                print(f"[Orchestrator] Validator result preview: {str(validator_result)[:200]}")
                state.final_relation = "ERROR: Invalid validator output"
                state.specific_relation = "ERROR: Invalid validator output"
                state.label_id = -1
                state.confidence = 0.0
                state.system_status = "failed"
        else:
            print(f"[Orchestrator] ERROR: No validator results")
            state.final_relation = "ERROR: Validator missing"
            state.specific_relation = "ERROR: Validator missing"
            state.label_id = -1
            state.confidence = 0.0
            state.system_status = "failed"
        
        print(f"\n[Orchestrator] Processing complete.")
        return state
    
    def _fallback_process(self, state):
        """Fallback when agents fail"""
        print("[Orchestrator] Using fallback processing")
        
        state.final_relation = "未知关系"
        state.specific_relation = "未知关系"
        state.label_id = -1
        state.confidence = 0.0
        state.system_status = "fallback"
        
        print(f"[Orchestrator] Fallback: Using default values")
        return state