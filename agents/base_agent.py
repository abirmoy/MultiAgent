from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseAgent(ABC):
    def __init__(self, llm_client, agent_name: str):
        self.llm_client = llm_client
        self.agent_name = agent_name
    
    @abstractmethod
    def execute(self, state) -> Dict[str, Any]:
        """Execute agent's specific task and return results"""
        pass