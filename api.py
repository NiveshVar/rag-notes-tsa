from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from rag_system import PDFNotesRAG

app = FastAPI(
    title="Medical RAG API - Hack-A-Cure",
    description="Advanced Medical Question Answering System",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class QueryResponse(BaseModel):
    answer: str
    contexts: List[str]

# Global RAG system instance
rag_system = None

@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup"""
    global rag_system
    try:
        print("🚀 Initializing Medical RAG System...")
        rag_system = PDFNotesRAG("./data")
        
        # Setup vector store
        rag_system.setup_vector_store()
        
        # Setup Gemini LLM
        api_key = os.getenv("GEMINI_API_KEY") # Loaded from .env
        if not api_key:
            print("❌ GEMINI_API_KEY NOT FOUND!")
            return False
            
        rag_system.setup_gemini_llm(api_key)
        
        print("✅ Medical RAG System Ready!")
        
    except Exception as e:
        print(f"❌ Startup failed: {e}")
        raise e

@app.get("/")
async def root():
    return {
        "message": "Medical RAG API - Hack-A-Cure 2025",
        "status": "healthy",
        "endpoints": {
            "POST /query": "Ask medical questions",
            "GET /health": "Health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    status = "healthy" if rag_system and rag_system.vector_store else "unhealthy"
    return {
        "status": status,
        "rag_ready": rag_system is not None,
        "vector_store_ready": rag_system.vector_store is not None if rag_system else False,
        "llm_ready": rag_system.genai_model is not None if rag_system else False
    }

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Main query endpoint for medical questions
    """
    try:
        # Validate input
        if not request.query or request.query.strip() == "":
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        if request.top_k < 1 or request.top_k > 10:
            raise HTTPException(status_code=400, detail="top_k must be between 1 and 10")
        
        if not rag_system:
            raise HTTPException(status_code=503, detail="RAG system not initialized")
        
        print(f"🔍 Processing query: '{request.query}' with top_k={request.top_k}")
        
        # Use RAG system to get answer
        result = rag_system.ask_question(
            question=request.query,
            k=request.top_k
        )
        
        # Extract contexts (plain strings)
        contexts = []
        if result.get("sources"):
            for doc in result["sources"][:request.top_k]:
                # Clean and truncate context text
                text = doc.page_content.strip()
                if len(text) > 500:  # Limit context length
                    text = text[:500] + "..."
                contexts.append(text)
        
        # Ensure we have the required fields
        answer = result.get("answer", "I cannot find this information in my study notes.")
        
        print(f"✅ Query processed successfully")
        
        return QueryResponse(
            answer=answer,
            contexts=contexts
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        timeout_keep_alive=60
    )