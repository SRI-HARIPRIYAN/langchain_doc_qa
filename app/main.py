from fastapi import FastAPI
from app.api.doc_qa_routes import router as docqa_router
from app.core.logger import logger
from app.core.config import settings
from dotenv import load_dotenv, find_dotenv
import os

load_dotenv(find_dotenv())

app = FastAPI(title="Document QA API", version="1.0.0")

print("Loaded GROQ_API_KEY:", os.getenv("GROQ_API_KEY"))
logger.info("Server startup complete.")

app.include_router(docqa_router)

@app.get("/")
async def root():
    return {"message": "LangChain + Groq + PGVector QA Server running 🚀"}