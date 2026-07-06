from fastapi import FastAPI
from pydantic import BaseModel

from Untitled import chat

app = FastAPI()


class Question(BaseModel):
    query: str


@app.post("/ask")
def ask(question: Question):
    answer = chat(question.query)
    return {"answer": answer}