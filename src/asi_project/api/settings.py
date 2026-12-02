from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from asi_project.api.schemas import PersistenceMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    api_key: SecretStr = Field(min_length=1)
    wandb_entity: str = Field(pattern=r"^[a-zA-Z0-9_.-]+$")
    wandb_api_key: SecretStr | None = None
    persistence_mode: PersistenceMode = "disabled"
    database_url: SecretStr = SecretStr("sqlite:///data/predictions.sqlite3")
