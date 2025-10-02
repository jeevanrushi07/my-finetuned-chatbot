import os
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
# load your fine-tuned model
pipe = pipeline("text-generation", model="jeevanrushi07/my-finetuned-chatbot",use_auth_token=os.getenv("HUGGINGFACE_HUB_TOKEN"))

app = FastAPI()

class Query(BaseModel):
    text: str

@app.post("/predict")
def predict(query: Query):
    result = pipe(query.text, max_new_tokens=128, temperature=0.7)
    return {"response": result[0]["generated_text"]}
