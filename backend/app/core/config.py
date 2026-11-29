from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from urllib.parse import parse_qs, urlparse


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "backend/.env"), extra="ignore")

    database_url: str = "sqlite:///./mindbridge-dev.sqlite3"
    jwt_secret_key: str = ""
    access_token_minutes: int = 15
    refresh_token_days: int = 14
    allowed_origins: str = "http://localhost:3000,http://localhost:8080"
    allowed_hosts: str = "localhost,127.0.0.1,testserver"
    environment: str = "development"
    bootstrap_specialist_email: str | None = None
    bootstrap_specialist_password: str | None = None

    @model_validator(mode="after")
    def require_secret_in_production(self):
        if self.environment == "production":
            if len(self.jwt_secret_key) < 32:
                raise ValueError("JWT_SECRET_KEY must be at least 32 characters in production")
            if not self.database_url.startswith("postgresql+psycopg://"):
                raise ValueError("Production DATABASE_URL must use PostgreSQL")
            sslmode = parse_qs(urlparse(self.database_url).query).get("sslmode", [""])[0]
            if sslmode not in {"require", "verify-ca", "verify-full"}:
                raise ValueError("Production DATABASE_URL must enable PostgreSQL TLS")
            if any("localhost" in origin or "127.0.0.1" in origin for origin in self.origins):
                raise ValueError("Production ALLOWED_ORIGINS must not include localhost")
            if not self.hosts or "*" in self.hosts:
                raise ValueError("Production ALLOWED_HOSTS must be explicit")
        if bool(self.bootstrap_specialist_email) != bool(self.bootstrap_specialist_password):
            raise ValueError("Set both bootstrap specialist credentials or neither")
        if self.bootstrap_specialist_password and len(self.bootstrap_specialist_password) < 16:
            raise ValueError("Bootstrap specialist password must be at least 16 characters")
        return self

    @property
    def origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def hosts(self) -> list[str]:
        return [host.strip() for host in self.allowed_hosts.split(",") if host.strip()]


settings = Settings()
