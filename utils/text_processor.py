from core.state import CheEntity


class TextProcessor:
    @staticmethod
    def extract_entity_context(
        text: str, entity: CheEntity, window_size: int = 20
    ) -> str:
        context_start = max(0, entity.start_idx - window_size)
        context_end = min(len(text), entity.end_idx + window_size)

        return text[context_start:context_end]

    @staticmethod
    def truncate_text(text: str, max_lengh: int) -> str:
        if len(text) <= max_lengh:
            return text
        return text[:max_lengh] + "..."

    @staticmethod
    def remove_other(text: str) -> str:
        return (
            text.replace("<think>", "")
            .replace("</think>", "")
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )
