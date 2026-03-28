from src.rag_system import PDFNotesRAG
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
from tqdm import tqdm
import time

def build_database():
    print("🏗️ Building FAISS database...")
    
    rag = PDFNotesRAG("./data")
    
    print("Step 1: Loading PDFs...")
    rag.load_pdfs()
    
    print("Step 2: Chunking documents...")
    rag.chunk_documents()
    
    print("Step 3: Creating FAISS index (this takes time)...")
    
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    print(f"Creating FAISS index for {len(rag.chunks)} chunks...")
    
    vector_store = FAISS.from_documents(rag.chunks, embeddings)
    
    os.makedirs("./faiss_index", exist_ok=True)
    vector_store.save_local("./faiss_index")
    
    print("✅ FAISS index created and saved!")
    
    print("Step 4: Setting up Gemini LLM...")
    rag.setup_gemini_llm(os.getenv("GEMINI_API_KEY"))
    
    print("✅ Database built successfully!")
    print("📁 FAISS index saved to ./faiss_index/")

if __name__ == "__main__":
    build_database()