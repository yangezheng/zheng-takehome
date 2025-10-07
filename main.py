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



@app.post("/v1/prefill", response_model=PrefillResponse)
async def prefill(request: PrefillRequest):
    """
    Extract payment information from email text and save to data.csv.
    Uses AI to extract: amount, currency, due_date, description, company, contact
    """
    try:
        # Use AI to extract structured data from the email
        extraction_prompt = f"""Extract the following information from the email below and return ONLY a valid JSON object with these exact fields:
- amount (numeric value only, no currency symbols)
- currency (3-letter currency code like USD, EUR, etc.)
- due_date (in YYYY-MM-DD format)
- description (brief description of what the invoice is for)
- company (the company sending the invoice)
- contact (email or phone contact information)

If a field is not found, use an empty string "".

Email:
{request.email_text}

Return only the JSON object, no additional text."""

        # Determine which API to use based on the model
        is_openrouter = "/" in request.model or request.model in [
            "deepseek/deepseek-r1-0528:free",
            "moonshotai/kimi-k2:free",
            "qwen/qwen3-235b-a22b:free",
        ]
        
        if is_openrouter:
            # Use OpenRouter
            async with httpx.AsyncClient() as client:
                headers = {
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                }
                
                payload = {
                    "model": request.model,
                    "messages": [{"role": "user", "content": extraction_prompt}],
                    "temperature": 0.1,  # Low temperature for consistent extraction
                }
                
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
                
                result = response.json()
                extracted_text = result["choices"][0]["message"]["content"]
        else:
            # Use OpenAI
            # Build parameters for OpenAI call
            openai_params = {
                "model": request.model,
                "messages": [{"role": "user", "content": extraction_prompt}],
            }
            
            # gpt-5 models only support default temperature of 1
            if not request.model.startswith("gpt-5"):
                openai_params["temperature"] = 0.1
            
            response = openai_client.chat.completions.create(**openai_params)
            extracted_text = response.choices[0].message.content
        
        # Parse the JSON response
        # Clean up the response in case there's markdown formatting
        extracted_text = extracted_text.strip()
        if extracted_text.startswith("```json"):
            extracted_text = extracted_text[7:]
        if extracted_text.startswith("```"):
            extracted_text = extracted_text[3:]
        if extracted_text.endswith("```"):
            extracted_text = extracted_text[:-3]
        extracted_text = extracted_text.strip()
        
        data = json.loads(extracted_text)
        
        # Ensure all required fields are present
        required_fields = ["amount", "currency", "due_date", "description", "company", "contact"]
        for field in required_fields:
            if field not in data:
                data[field] = ""
        
        # Write to CSV
        file_exists = os.path.exists("data.csv")
        
        with open("data.csv", "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=required_fields)
            
            # Write header if file is new
            if not file_exists:
                writer.writeheader()
            
            writer.writerow({
                "amount": data["amount"],
                "currency": data["currency"],
                "due_date": data["due_date"],
                "description": data["description"],
                "company": data["company"],
                "contact": data["contact"],
            })
        
        return PrefillResponse(
            success=True,
            message="data extracted and written"
        )
    
    except Exception as e:
        return PrefillResponse(
            success=False,
            message=f"something went wrong: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8090)