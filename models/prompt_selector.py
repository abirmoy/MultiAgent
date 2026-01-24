from config.settings import settings

if settings.LANGUAGE == "en":
    from models.prompt_en import (
        analysis_prompt,
        candidate_prompt,
        selection_prompt,
        plan_prompt
    )
else:
    from models.prompt import (
        analysis_prompt,
        candidate_prompt,
        selection_prompt,
        plan_prompt
    )

__all__ = [
    "analysis_prompt",
    "candidate_prompt",
    "selection_prompt",
    "plan_prompt"
]