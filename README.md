Task: from Single agent Changed to: Multiple agents

Agent 1: Obtain the chemical properties of entity1 and entity2. Query the LLM to obtain these properties.

Agent 2: Obtain the syntactic relations between entity1 and entity2. Important relations such as predicates between the two entity terms.

Agent 3: Obtain the reaction context of the text. The text contains entity1 and entity2, describing a reaction context for entity1 and entity2.

Agent 4: Obtain the mechanism of the chemical reaction described by the text.

Agent 5: Obtain the possible reaction types of entity1 and entity2. Provide 3 candidate relation types (selected from 51 relation types), prioritizing the third level.

Agent 6: Validate the 3 candidate relation types, select one relation type as the final prediction result.

Finally: Evaluate the results: P, R, F1.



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
Agent 5: Relation Type Candidate Generator
    ↓
Agent 6: Relation Type Validator
    ↓
Final Prediction