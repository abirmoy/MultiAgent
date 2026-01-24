# In models/__init__.py or config/settings.py
LANGUAGE = "en"  # or "zh"

# In each node, import appropriate prompts
if LANGUAGE == "en":
    from models.prompt_en import *
else:
    from models.prompt import *