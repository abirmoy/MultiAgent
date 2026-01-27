import json
from typing import Dict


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
        
        return agents
    
    def process(self, state):
        """Execute all agents in sequence."""
        print(f"[Orchestrator] Starting multi-agent processing...")
        
        if not self.agents:
            print("[Orchestrator] No agents available, using fallback")
            return self._fallback_process(state)
        
        # Initialize agent_results
        state.agent_results = {}
        
        # Execute each agent
        for agent_name, agent in self.agents.items():
            print(f"[Orchestrator] Executing {agent_name} agent...")
            try:
                result = agent.execute(state)
                state.agent_results[agent_name] = result
                print(f"[Orchestrator] {agent_name} completed successfully")
            except Exception as e:
                print(f"[Orchestrator] Agent {agent_name} failed: {e}")
                state.agent_results[agent_name] = {"error": str(e)}
        
        # Try to get final result from validator
        if 'validator' in state.agent_results:
            final = state.agent_results['validator']
            if isinstance(final, dict):
                # Get specific relation and labelId
                state.final_relation = final.get('top_level', '未知关系')  # Top-level
                state.specific_relation = final.get('final_relation', '未知关系')  # Specific
                state.label_id = final.get('labelId', -1)  # labelId
                state.confidence = final.get('confidence', 0.0)
        
        # Get candidates if available
        if 'candidate' in state.agent_results:
            cand_result = state.agent_results['candidate']
            if isinstance(cand_result, dict) and 'candidate_relations' in cand_result:
                state.relation_candidates = [
                    cand['relation'] for cand in cand_result['candidate_relations']
                ]
        
        # If no valid results, use fallback
        if not state.final_relation or state.final_relation == '未知关系':
            print("[Orchestrator] No valid results from agents, using fallback")
            return self._fallback_process(state)
        
        print(f"[Orchestrator] Processing complete.")
        print(f"[Orchestrator] Top-level: {state.final_relation}")
        print(f"[Orchestrator] Specific: {state.specific_relation}")
        print(f"[Orchestrator] LabelId: {state.label_id}")
        return state
    
    def _fallback_process(self, state):
        """Fallback processing when agents don't work."""
        print("[Orchestrator] Using fallback processing")
        
        prompt = f"""
        What is the chemical relation between {state.entity1.entity} and {state.entity2.entity}?
        
        Text: {state.input_text[:500]}
        
        Choose from: 包含, 组成与结构, 属性, 反应与转化, 共同组成物, 其他
        
        Output JSON: {{
            "labelId": 9,
            "relation": "反应生成",
            "top_level": "反应与转化",
            "reason": "简短理由"
        }}
        """
        
        try:
            response = self.llm_client.generate_response(prompt, max_tokens=200)
            result = json.loads(response.replace("```json", "").replace("```", "").strip())
            state.final_relation = result.get("top_level", "未知关系")
            state.specific_relation = result.get("relation", "未知关系")
            state.label_id = result.get("labelId", -1)
            state.confidence = 0.8
            state.relation_candidates = [state.final_relation]
        except Exception as e:
            print(f"[Orchestrator] Fallback failed: {e}")
            state.final_relation = "未知关系"
            state.specific_relation = "未知关系"
            state.label_id = -1
            state.confidence = 0.0
            state.relation_candidates = []
        
        return state