import os
import csv
import json
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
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

openai_client = OpenAI(api_key=OPENAI_API_KEY)

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """
    Chat completions endpoint compatible with OpenAI API.
    Supports gpt-5-mini (OpenAI) and free models from OpenRouter.
    """
    try:
        # Check if it's an OpenRouter model (contains "/" or is a known free model)
        is_openrouter = "/" in request.model or request.model in [
            "deepseek/deepseek-r1-0528:free",
            "moonshotai/kimi-k2:free",
            "qwen/qwen3-235b-a22b:free",
        ]
        
        if is_openrouter:
            # Route to OpenRouter
            async with httpx.AsyncClient() as client:
                headers = {
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                }
                
                payload = {
                    "model": request.model,
                    "messages": [msg.dict() for msg in request.messages],
                }
                
                if request.temperature is not None:
                    payload["temperature"] = request.temperature
                if request.max_tokens is not None:
                    payload["max_tokens"] = request.max_tokens
                if request.stream is not None:
                    payload["stream"] = request.stream
                
                response = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60.0,
                )
                
                if response.status_code != 200:
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=f"OpenRouter API error: {response.text}",
                    )
                
                return response.json()
        else:
            # Route to OpenAI
            params = {
                "model": request.model,
                "messages": [msg.dict() for msg in request.messages],
                "temperature": request.temperature,
                "stream": request.stream,
            }
            
            # Use max_completion_tokens for gpt-5 models, max_tokens for others
            if request.max_tokens is not None:
                if request.model.startswith("gpt-5"):
                    params["max_completion_tokens"] = request.max_tokens
                else:
                    params["max_tokens"] = request.max_tokens
            
            response = openai_client.chat.completions.create(**params)
            
            # Convert to dict for JSON response
            return response.model_dump()
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8090)