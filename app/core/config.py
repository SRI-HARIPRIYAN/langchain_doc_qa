import os
from dotenv import load_dotenv,find_dotenv
from .logger import logger

dotenv_path = find_dotenv()
logger.info({"message":f"env path:  {dotenv_path}"})
load_dotenv(dotenv_path=dotenv_path)

class Settings:
    GROQ_API_KEY= os.getenv("GROQ_API_KEY")
    LANG_SMITH_API_KEY = os.getenv("LANG_SMITH_API_KEY")
    POSTGRES_CONN_URL=os.getenv("POSTGRES_CONN_URL")
    LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2")
    
    def PGVECTOR_CONNECTION_STRING(self):
        return self.PGVECTOR_CONNECTION_STRING
    
    def configure_env(self):
        os.environ["GROQ_API_KEY"] = ""
        os.environ["LANG_SMITH_API_KEY"] = ""
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["COHERE_API_KEY"] = ""
    
settings = Settings()
settings.configure_env()