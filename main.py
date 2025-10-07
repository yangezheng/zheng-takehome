import os
import csv
import json
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
from openai import OpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

app = FastAPI(title="AI Server")

class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: Optional[float] = 1.0
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False

class PrefillRequest(BaseModel):
    email_text: str
    model: Optional[str] = "gpt-5-mini"

class PrefillResponse(BaseModel):
    success: bool
    message: str


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8090)