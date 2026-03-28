# Medical Assistant Pro ⚕️

An advanced Retrieval-Augmented Generation (RAG) system designed for medical study notes. Built for **Hack-A-Cure 2025**.

## 🚀 Features
- **Multi-modal Input**: Ask questions via Text or Voice.
- **High-Precision RAG**: Uses LangChain, FAISS, and Gemini 2.0 Flash.
- **Smart Correction**: Corrects medical terminology in queries.
- **Confidence Scoring**: Transparent reliability metrics for every answer.
- **Medical Modes**: Choose between "Technical" and "Simple" explanations.

## 🛠️ Tech Stack
- **Frontend**: Streamlit
- **Backend**: FastAPI
- **Embeddings**: Sentence-Transformers (all-MiniLM-L6-v2)
- **LLM**: Google Gemini 2.0 Flash
- **Vector DB**: FAISS

## 📦 Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd RAG-Notes-TSA
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Key**:
   Create a `.env` file in the root directory and add your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

4. **Add your data**:
   Place your medical PDF notes in the `data/` directory.

5. **Run the Application**:
   - **Streamlit App**: `streamlit run app.py`
   - **FastAPI Backend**: `python api.py`

## 📄 License
MIT License
