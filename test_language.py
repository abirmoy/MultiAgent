# test_language.py
from config.settings import settings
print(f"Current language: {settings.LANGUAGE}")

from models.prompt_selector import analysis_prompt
print("Prompt selector imported successfully")