from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from qa import answer

app = FastAPI(title="Institute 360 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Question(BaseModel):
    question: str


class ChatMessage(BaseModel):
    message: str


@app.get("/")
def home():
    return FileResponse("templates/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question):
    reply, sources = answer(body.question)
    return {"answer": reply, "sources": sources}


@app.post("/chat")
def chat(body: ChatMessage):
    reply, sources = answer(body.message)
    return {"reply": reply, "sources": sources}