from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://nightrun:nightrun@localhost:5432/nightrun"
    database_url_sync: str = "postgresql://nightrun:nightrun@localhost:5432/nightrun"
    anthropic_api_key: str = ""
    stripe_secret_key: str = ""
    stripe_webhook_secret: str = ""
    wandb_api_key: str = ""
    mlflow_tracking_uri: str = "http://localhost:5000"
    hf_token: str = ""
    secret_key: str = "change-me-in-production"
    git_workspace: str = "/tmp/nightrun/workspaces"
    max_depth: int = 5
    max_experiments_per_session: int = 50
    token_budget: int = 180000
    dry_run: bool = False

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

@lru_cache
def get_settings() -> Settings:
    return Settings()
