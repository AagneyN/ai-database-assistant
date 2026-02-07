from fastapi import FastAPI
from backend.rag import ask_question

app = FastAPI()

@app.post("/chat")
def chat(query: str):
    return {
        "response": ask_question(query)
    }
