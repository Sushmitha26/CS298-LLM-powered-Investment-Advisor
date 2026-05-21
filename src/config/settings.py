import os
from dotenv import load_dotenv

# Load environment variables from a .env file if present
load_dotenv()

class Settings:
    """
    Application configuration settings.
    """
    
    # API Settings
    API_PORT: int = int(os.getenv("API_PORT", 8000))
    API_HOST: int = os.getenv("API_HOST", "0.0.0.0")
    
    # Data Paths
    DATA_DIR: str = os.getenv("DATA_DIR", "data/")
    
    # Model Configuration (Placeholders)
    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gpt-4")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    
    # Keys (Do not commit actual keys)
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    
settings = Settings()

