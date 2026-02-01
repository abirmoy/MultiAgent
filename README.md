# Chemical Relation Extraction Agent System

A multi-agent system for extracting chemical relationships between entities in scientific texts, using specialized agents for comprehensive chemical analysis.

## Overview

This system uses **6 specialized AI agents** to analyze chemical relationships between two entities in a text. Each agent focuses on a specific aspect of chemical analysis, providing comprehensive and accurate relation extraction.

## Architecture

```
Input Text & Entities
        ↓
Agent 1: Chemical Property Extractor
        ↓
Agent 2: Syntactic Relation Analyzer
        ↓
Agent 3: Reaction Context Analyzer
        ↓
Agent 4: Reaction Mechanism Analyzer
        ↓
Agent 5: Relation Type Candidate Generator (51 relation types)
        ↓
Agent 6: Relation Type Validator
        ↓
Final Prediction (with confidence score)

Input Text → Orchestrator
             ├── PropertyAgent (parallel)
             ├── SyntacticAgent (parallel) 
             ├── ContextAgent (parallel)
             ├── MechanismAgent (parallel)
             ↓
             CandidateAgent (Uses ONLY TEXT, NOT other agents' outputs)
             ↓  
             ValidatorAgent (Consolidates ALL agents + candidates)
             ↓
Final Output
```

## Project Structure

```
.
├── agents/                   # Multi-agent system
│   ├── base_agent.py         # Base agent class
│   ├── property_agent.py     # Agent 1: Chemical properties
│   ├── syntactic_agent.py    # Agent 2: Syntactic relations
│   ├── context_agent.py      # Agent 3: Reaction context
│   ├── mechanism_agent.py    # Agent 4: Reaction mechanism
│   ├── candidate_agent.py    # Agent 5: Candidate generation
│   ├── validator_agent.py    # Agent 6: Final validation
│   └── orchestrator.py       # Coordinates all agents
├── config/
│   ├── relations.py          # 51 chemical relation definitions
│   └── settings.py           # Model configuration
├── core/
│   ├── agent.py              # Main agent interface
│   ├── state.py              # Data models
│   └── workflow.py           # Single agent workflow
├── models/
│   ├── llm_client.py         # LLM interface (Ollama)
│   └── prompt.py             # Prompt templates
└── evaluate_multi_agent.py   # Evaluation script
```

##  Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repository-url>
cd Agent

# Create virtual environment
conda create -n agent python=3.9
conda activate agent

# Install dependencies
pip install -r requirements.txt

# Ensure Ollama is running with llama3.2
ollama pull llama3.2:latest
```

### 2. Single Sample Testing

```bash
python main.py
```

### 3. Run Multi-Agent Evaluation

```bash
# Test with 5 samples from one file
python evaluate_multi_agent.py --max-samples 5

# Test with 2 samples from each file (11 files × 2 = 22 samples)
python evaluate_multi_agent.py --evaluate-all --max-samples-per-file 2

# Use single agent mode for comparison
python evaluate_multi_agent.py --max-samples 5 --mode single
```

## Input Format

### Single Sample

```python
{
    "text": "the advantageous effects of the present invention are as follows: (1) in the present invention, bicarbonate ions are used to replace chloride ions...",
    "entity1": "bicarbonate",
    "entity1_start": 96,
    "entity1_end": 105,
    "entity2": "lithium carbonate",
    "entity2_start": 310,
    "entity2_end": 324
}
```

### Evaluation (EnChemRE Dataset)

```json
[
  {
    "id": 10001,
    "text": "the advantageous effects of the present invention are as follows...",
    "entity1": "bicarbonate",
    "entity2": "lithium carbonate",
    "from_entity": "bicarbonate",
    "to_entity": "lithium carbonate",
    "from_offset": 96,
    "to_offset": 310,
    "ambiguous": "1",
    "labelId": 9
  }
]
```

## Output Format

### Single Prediction

```json
{
  "final_relation": "反应与转化",
  "confidence": 0.85,
  "relation_candidates": ["反应生成", "置换反应", "加成反应"],
  "agent_results": {
    "property_agent": {},
    "syntactic_agent": {},
    "context_agent": {},
    "mechanism_agent": {},
    "candidate_agent": {},
    "validator_agent": {}
  }
}
```

### Evaluation Results

Generated files:

- `multi-agent_detailed_results.json`
- `multi-agent_summary.txt`
- `multi-agent_results.csv`

## ️ Configuration

### Model Settings (`config/settings.py`)

```python
MODEL_CONFIG = {
    "base_url": "http://127.0.0.1:11434/v1",
    "api_key": "ollama",
    "model_name": "llama3.2:latest",
    "temperature": 0.1,
    "max_tokens": 1500,
}
```

### Chemical Relations (`config/relations.py`)

- **Level 1**: 6 top-level categories
  - 包含
  - 组成与结构
  - 属性
  - 反应与转化
  - 共同组成物
  - 其他

- **Level 2–3**: 45 specific relations
  - 反应生成
  - 置换反应
  - 加成反应
  - etc.

##  Performance

| Metric | Single Agent | Multi-Agent |
|------|-------------|-------------|
| Accuracy | - | - |
| Time / Sample | - | - |
| Specificity | Top-level | Level 2–3 |
| Analysis Depth | Basic | Comprehensive |

##  Usage Examples

### Programmatic Usage

```python
from core.agent import ChemicalRelationAgent

agent = ChemicalRelationAgent(use_multi_agent=True)

result = agent.process(
    text="...chemical text...",
    entity1="NaOH",
    entity1_start=10,
    entity1_end=14,
    entity2="HCl",
    entity2_start=50,
    entity2_end=53
)

print(result.final_relation)
print(result.confidence)
```

### Command Line Evaluation

```bash
python evaluate_multi_agent.py --max-samples 5
python evaluate_multi_agent.py --evaluate-all --max-samples-per-file 10 --total-max-samples 50
python evaluate_multi_agent.py --max-samples 10 --mode single
python evaluate_multi_agent.py --max-samples 10 --mode multi
```

## Important Notes

### Performance


- Start with small sample sizes for testing

### Requirements

- Ollama running locally with `llama3.2:latest`
- Minimum 16GB RAM recommended
- Python 3.9 or higher

### Dataset Location

```
enChemRE/
├── output_001_10001_15000 (5000)_qiyi.json
├── output_001_15001_16470 (1470)_qiyi.json
└── ... (11 files total)
```

##  Troubleshooting

### Ollama Not Running

```bash
ollama serve
ollama pull llama3.2:latest
```

### Import Errors

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

### Memory Issues

```bash
python evaluate_multi_agent.py --max-samples 2
```

### Slow Processing

- Use `--mode single` for faster testing
- Reduce sample size

##  License

This project is for research purposes only.

---

**Last Updated**: January 2025  
**Accuracy**: -
**Processing Speed**: -

