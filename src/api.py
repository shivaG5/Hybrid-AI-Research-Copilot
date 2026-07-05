from fastapi import FastAPI
from pydantic import BaseModel

from src.pipeline import ResearchPipeline

app = FastAPI(
    title="AI Research Copilot",
    description="Production Hybrid RAG API",
    version="1.0.0",
)

# Initialize the pipeline only once when the server starts
pipeline = ResearchPipeline()


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    answer: str


@app.get("/")
def home():
    return {
        "message": "AI Research Copilot API is running 🚀"
    }


@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest):

    result = pipeline.ask(request.question)

    return{
      "question": request.question,
      "answer": result["answer"],
    }