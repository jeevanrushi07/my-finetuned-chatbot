import os
from fastapi import FastAPI
from transformers import pipeline

app = FastAPI()

# Load model from Hugging Face
pipe = pipeline(
    "text-generation",
    model="jeevanrushi07/my-finetuned-chatbot",
    token=os.getenv("HUGGINGFACE_HUB_TOKEN")  # use token
)

@app.get("/")
def home():
    return {"message": "API is running 🚀"}

@app.get("/generate")
def generate(prompt: str):
    result = pipe(prompt, max_length=100, num_return_sequences=1)
    return {"response": result[0]["generated_text"]}
