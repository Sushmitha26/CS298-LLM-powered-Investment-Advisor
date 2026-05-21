from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="LLM-Powered Investment Advisor", version="0.1.0")

# --- Pydantic Models ---
class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    answer: str
    sources: list[str] = []

# --- Routes ---

@app.get("/health")
def health_check():
    """Health check endpoint to ensure API is running."""
    return {"status": "ok"}

@app.post("/ask", response_model=QuestionResponse)
def ask_question(payload: QuestionRequest):
    """
    Endpoint for RAG-based Q&A.
    
    Args:
        payload: Contains the user's question.
        
    Returns:
        A response containing the answer and source documents.
    """
    # TODO: Initialize RAGPipeline and call answer_question(payload.question)
    return QuestionResponse(
        answer=f"Placeholder answer for: {payload.question}",
        sources=["doc_1", "doc_2"]
    )

@app.get("/investment-score/{ticker}")
def get_investment_score(ticker: str):
    """
    Endpoint to get the long-term investment score for a company.
    
    Args:
        ticker: The stock symbol (e.g., AAPL).
        
    Returns:
        JSON with the score and explanation.
    """
    # TODO: Load fundamentals for 'ticker'
    # TODO: Instantiate InvestmentScoringModel and compute score
    return {
        "ticker": ticker.upper(),
        "score": 0.0,
        "explanation": "Placeholder explanation for investment score."
    }

@app.get("/fraud-check/{ticker}")
def check_fraud(ticker: str):
    """
    Endpoint to run anomaly detection on the ticker's price/volume data.
    
    Args:
        ticker: The stock symbol (e.g., TSLA).
        
    Returns:
        JSON with anomaly detection results.
    """
    # TODO: Load price history for 'ticker'
    # TODO: Instantiate FraudDetector and run check
    return {
        "ticker": ticker.upper(),
        "is_anomalous": False,
        "details": "Placeholder for fraud detection results."
    }

if __name__ == "__main__":
    import uvicorn
    # TODO: Use settings for host/port
    uvicorn.run(app, host="0.0.0.0", port=8000)

