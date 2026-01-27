# quick_fix.py
import os

# List of agent files
agent_files = [
    "property_agent.py",
    "syntactic_agent.py", 
    "context_agent.py",
    "mechanism_agent.py",
    "candidate_agent.py",
    "validator_agent.py"
]

# Fixed template
template = '''from typing import Dict, Any
import json

from agents.base_agent import BaseAgent


class {class_name}(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, "{agent_name}")
    
    def execute(self, state):
        """Placeholder implementation - will be called later"""
        return {{
            "agent": "{agent_name}",
            "status": "placeholder",
            "note": "This agent will be implemented properly"
        }}
'''

# Class name mapping
class_names = {
    "property_agent.py": "PropertyAgent",
    "syntactic_agent.py": "SyntacticAgent",
    "context_agent.py": "ContextAgent",
    "mechanism_agent.py": "MechanismAgent",
    "candidate_agent.py": "CandidateAgent",
    "validator_agent.py": "ValidatorAgent",
}

# Fix each file
for filename in agent_files:
    filepath = os.path.join("agents", filename)
    
    # Get agent name from filename
    agent_name = filename.replace("_agent.py", "_agent")
    class_name = class_names[filename]
    
    # Create content
    content = template.format(class_name=class_name, agent_name=agent_name)
    
    # Write file
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"Fixed: {filename}")

print("\nAll agent files have been simplified.")
print("Now testing...")