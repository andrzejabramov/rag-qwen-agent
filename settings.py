# settings.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OLLAMA_MODEL: str = "qwen3:8b"
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    CHROMA_PATH: str = "./chroma_db"
    DATA_PATH: str = "./data"

    class Config:
        env_file = ".env"

settings = Settings()