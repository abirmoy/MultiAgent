# class Settings:
#     MODEL_CONFIG = {
#         "base_url": "http://10.1.3.166:8101/v1/",
#         "api_key": "EMPTY",
#         "model_name": "Qwen3-32B",
#         "temperature": 0.1,
#         "max_tokens": 1500,
#     }

#     TEXT_PROCESSING = {
#         "context_window_size": 10,
#         "max_candidates": 3,
#     }


# settings = Settings()
# config/settings.py
class Settings:
    MODEL_CONFIG = {
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key": "ollama",  # Can be any string, Ollama ignores it
        "model_name": "llama3.2:latest",  # Use the exact name from Ollama
        "temperature": 0.1,
        "max_tokens": 1500,
    }

    TEXT_PROCESSING = {
        "context_window_size": 10,
        "max_candidates": 3,
    }
    LANGUAGE = "en"  # Change to "zh" for Chinese


settings = Settings()