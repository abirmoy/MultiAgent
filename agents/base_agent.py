# ./agents/base_agent.py
from abc import ABC, abstractmethod
from typing import Dict, Any
import traceback


class BaseAgent(ABC):
    def __init__(self, llm_client, agent_name: str):
        self.llm_client = llm_client
        self.agent_name = agent_name
    
    @abstractmethod
    def execute(self, state) -> str:
        """Execute agent's specific task and return results as string (no JSON parsing)"""
        pass
    
    def _handle_error(self, e: Exception, fallback_response: str) -> str:
        """Standard error handling for all agents"""
        error_msg = f"[{self.agent_name}] Exception: {str(e)}"
        print(error_msg)
        print(f"[{self.agent_name}] Traceback: {traceback.format_exc()[:200]}...")
        return fallback_response