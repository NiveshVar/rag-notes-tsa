import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
import streamlit as st
from src.rag_system import PDFNotesRAG
import speech_recognition as sr
import io
from audio_recorder_streamlit import audio_recorder

st.set_page_config(
    page_title="Medical Assistant Pro",
    page_icon="⚕️",
    layout="centered"
)

st.markdown("""
<style>
    .main {
        padding: 1rem;
    }
    .terminal-output {
        font-family: 'Courier New', monospace;
        font-size: 14px;
        line-height: 1.4;
        margin-bottom: 10px;
    }
    .user-text {
        color: #00ff00;
        font-weight: bold;
    }
    .assistant-text {
        color: #ffffff;
    }
    .source-text {
        color: #888888;
        font-size: 12px;
        margin-left: 20px;
    }
    .sources-container {
        background-color: #1a1a1a;
        padding: 10px;
        border-radius: 5px;
        margin-top: 10px;
        border-left: 3px solid #00ff00;
    }
    .source-item {
        font-family: 'Courier New', monospace;
        font-size: 11px;
        color: #cccccc;
        margin: 2px 0;
    }
    .confidence-high { color: #4CAF50; font-weight: bold; }
    .confidence-medium { color: #FF9800; font-weight: bold; }
    .confidence-low { color: #f44336; font-weight: bold; }
    .corrected-query { 
        color: #FFD700; 
        font-style: italic;
        font-size: 12px;
    }
    .voice-indicator {
        color: #FF6B6B;
        font-weight: bold;
        font-size: 12px;
    }
    .input-mode-toggle {
        background-color: #2b2b2b;
        padding: 5px;
        border-radius: 5px;
        margin: 5px 0;
    }
    .toggle-container {
        background-color: #2b2b2b;
        padding: 8px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .stTextInput > div > div > input {
        font-family: 'Courier New', monospace;
        background-color: black;
        color: white;
        border: 1px solid #00ff00;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "rag" not in st.session_state:
    st.session_state.rag = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "setup_done" not in st.session_state:
    st.session_state.setup_done = False
if "conversation_context" not in st.session_state:
    st.session_state.conversation_context = []
if "explanation_mode" not in st.session_state:
    st.session_state.explanation_mode = "technical"
if "input_mode" not in st.session_state:
    st.session_state.input_mode = "text"
if "voice_processed" not in st.session_state:
    st.session_state.voice_processed = False

def setup_rag():
    """Initialize the RAG system with FAISS"""
    try:
        with st.spinner("🚀 Initializing Advanced Medical System..."):
            # Use same FAISS path as API
            rag = PDFNotesRAG("./data", persist_directory="./faiss_index")
            
            # Check if FAISS index exists
            if os.path.exists("./faiss_index") and any(fname.endswith('.faiss') for fname in os.listdir("./faiss_index")):
                st.info("📂 Loading existing FAISS database...")
                vector_store = rag.setup_vector_store(force_recreate=False)
            else:
                st.warning("🛠️ No existing database found. Creating new FAISS index (this may take a while)...")
                vector_store = rag.setup_vector_store(force_recreate=True)
            
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                st.error("❌ GEMINI_API_KEY NOT FOUND! Please set it in your .env file.")
                return False
            rag.setup_gemini_llm(api_key)
            
        st.session_state.rag = rag
        st.session_state.setup_done = True
        return True
            
    except Exception as e:
        st.error(f"Setup failed: {str(e)}")
        return False

def transcribe_audio(audio_bytes):
    """Transcribe audio bytes to text using speech recognition"""
    try:
        r = sr.Recognizer()
        audio_file = sr.AudioFile(io.BytesIO(audio_bytes))
        
        with audio_file as source:
            r.adjust_for_ambient_noise(source)
            audio = r.record(source)
            
        text = r.recognize_google(audio)
        return text
        
    except sr.UnknownValueError:
        return "Could not understand audio"
    except sr.RequestError as e:
        return f"Error with speech recognition service: {e}"
    except Exception as e:
        return f"Error processing audio: {e}"

# Sidebar for settings
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    
    # Explanation mode toggle
    mode = st.radio(
        "Explanation Mode:",
        ["Technical", "Simple"],
        index=0 if st.session_state.explanation_mode == "technical" else 1
    )
    st.session_state.explanation_mode = mode.lower()
    
    # Input mode toggle
    input_mode = st.radio(
        "Input Mode:",
        ["Text", "Voice"],
        index=0 if st.session_state.input_mode == "text" else 1
    )
    st.session_state.input_mode = input_mode.lower()
    
    # Database status
    st.markdown("---")
    st.markdown("### 🗄️ Database Status")
    if os.path.exists("./faiss_index") and any(fname.endswith('.faiss') for fname in os.listdir("./faiss_index")):
        st.success("✅ FAISS database ready")
    else:
        st.warning("❌ No database found")
    
    st.markdown("### 🎯 Features")
    st.markdown("""
    - ✅ Voice & Text Input
    - ✅ Confidence Scoring
    - ✅ Smart Query Correction  
    - ✅ Conversation Memory
    - ✅ Dual Explanation Modes
    - ✅ Citation-Backed Answers
    """)

if not st.session_state.setup_done:
    if setup_rag():
        st.success("✅ Advanced Medical System Ready!")

st.markdown("### 🏥 Medical Assistant Pro")
st.markdown("---")

# Display chat messages
for message in st.session_state.messages:
    if message["role"] == "user":
        if message.get("voice_input"):
            st.markdown(f'<div class="voice-indicator">🎤 Voice Input</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="terminal-output"><span class="user-text">You:</span> {message["content"]}</div>', unsafe_allow_html=True)
    else:
        if message.get("corrected_query"):
            st.markdown(f'<div class="corrected-query">🔍 Corrected query: "{message["corrected_query"]}"</div>', unsafe_allow_html=True)
        
        st.markdown(f'<div class="terminal-output"><span class="assistant-text">Assistant:</span> {message["content"]}</div>', unsafe_allow_html=True)
        
        if message.get("confidence"):
            confidence = message["confidence"]
            if confidence > 70:
                confidence_class = "confidence-high"
                emoji = "🟢"
            elif confidence > 40:
                confidence_class = "confidence-medium" 
                emoji = "🟡"
            else:
                confidence_class = "confidence-low"
                emoji = "🔴"
            
            st.markdown(f'<div class="source-text">{emoji} Confidence: <span class="{confidence_class}">{confidence:.1f}%</span></div>', unsafe_allow_html=True)
        
        if message.get("sources"):
            sources_html = '<div class="sources-container">'
            sources_html += '<div style="color: #00ff00; font-size: 12px; margin-bottom: 8px;">📚 Sources:</div>'
            
            unique_sources = {}
            for src in message["sources"]:
                unit = src.metadata.get('unit', 'Unknown')
                page = src.metadata.get('page', 0) + 1
                key = f"{unit}_pg{page}"
                if key not in unique_sources:
                    unique_sources[key] = {
                        'unit': unit,
                        'page': page,
                        'count': 1
                    }
                else:
                    unique_sources[key]['count'] += 1
            
            for i, (key, source_info) in enumerate(unique_sources.items()):
                if i < 5:
                    sources_html += f'<div class="source-item">• {source_info["unit"]} : Page {source_info["page"]}</div>'
            
            sources_html += '</div>'
            st.markdown(sources_html, unsafe_allow_html=True)

st.markdown("---")

# Input area based on selected mode
if st.session_state.input_mode == "voice":
    st.markdown("### 🎤 Voice Input")
    st.markdown("Click the microphone and speak your medical question:")
    
    audio_bytes = audio_recorder(
        text="Click to start recording",
        recording_color="#e8baff",
        neutral_color="#6aa36f",
        icon_name="microphone",
        pause_threshold=2.0
    )
    
    if audio_bytes and not st.session_state.voice_processed:
        with st.spinner("🔄 Processing voice input..."):
            transcribed_text = transcribe_audio(audio_bytes)
            
            if transcribed_text and "error" not in transcribed_text.lower() and "could not understand" not in transcribed_text.lower():
                st.info(f"🎤 Transcribed: \"{transcribed_text}\"")
                
                st.session_state.voice_processed = True
                st.session_state.conversation_context.append(f"User: {transcribed_text}")
                st.session_state.messages.append({
                    "role": "user", 
                    "content": transcribed_text,
                    "voice_input": True
                })
                
                if st.session_state.rag:
                    try:
                        result = st.session_state.rag.ask_question(
                            transcribed_text, 
                            conversation_context=st.session_state.conversation_context,
                            explanation_mode=st.session_state.explanation_mode
                        )
                        
                        st.session_state.conversation_context.append(f"Assistant: {result.get('answer', '')}")
                        
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": result.get("answer", "No answer found."),
                            "sources": result.get("sources", []),
                            "confidence": result.get("confidence", 0),
                            "corrected_query": result.get("corrected_query")
                        })
                    except Exception as e:
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": f"Error: {str(e)}"
                        })
                
                st.rerun()
            else:
                st.error(f"❌ Could not transcribe audio: {transcribed_text}")
                st.session_state.voice_processed = True
    
    elif not audio_bytes:
        st.session_state.voice_processed = False

else:
    st.markdown("### ⌨️ Text Input")
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        prompt = st.text_input(
            "Ask a medical question:",
            key="user_input",
            label_visibility="collapsed",
            placeholder="Type your medical question here..."
        )
    with col2:
        send_clicked = st.button("🚀 Send")
    with col3:
        clear_clicked = st.button("🗑️ Clear")

    if clear_clicked:
        st.session_state.messages = []
        st.session_state.conversation_context = []
        st.session_state.voice_processed = False
        st.rerun()

    if send_clicked and prompt.strip():
        st.session_state.conversation_context.append(f"User: {prompt}")
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        if st.session_state.rag:
            with st.spinner("🔍 Analyzing with advanced features..."):
                try:
                    result = st.session_state.rag.ask_question(
                        prompt, 
                        conversation_context=st.session_state.conversation_context,
                        explanation_mode=st.session_state.explanation_mode
                    )
                    
                    st.session_state.conversation_context.append(f"Assistant: {result.get('answer', '')}")
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": result.get("answer", "No answer found."),
                        "sources": result.get("sources", []),
                        "confidence": result.get("confidence", 0),
                        "corrected_query": result.get("corrected_query")
                    })
                except Exception as e:
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": f"Error: {str(e)}"
                    })
        else:
            st.session_state.messages.append({
                "role": "assistant", 
                "content": "System not ready."
            })
        
        st.rerun()

if st.session_state.input_mode == "voice" and st.session_state.voice_processed:
    if st.button("🔄 Record New Voice Input"):
        st.session_state.voice_processed = False
        st.rerun()