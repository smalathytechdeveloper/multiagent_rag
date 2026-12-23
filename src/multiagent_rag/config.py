from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):

   
    groq_api_key: str = Field(validation_alias="GROQ_API_KEY")

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT /".env",
        env_file_encoding="utf-8"
    )

settings = Settings()