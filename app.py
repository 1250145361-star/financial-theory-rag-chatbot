# 💡 Financial Theory RAG Chatbot (Final Version)
# ✅ Fully compatible with new LangChain structure

import streamlit as st
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ChatMessage
from langchain_core.callbacks import BaseCallbackHandler
from dotenv import load_dotenv
from pdfminer.high_level import extract_text

# Load environment variables
load_dotenv()

# ========== Stream Handler for Real-Time Response ==========
class StreamHandler(BaseCallbackHandler):
    def __init__(self, container, initial_text=""):
        self.container = container
        self.text = initial_text

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.text)


# ========== Function: Extract Text from PDF ==========
def get_pdf_text(filename):
    raw_text = extract_text(filename)
    return raw_text


# ========== Function: Process Uploaded File ==========
def process_uploaded_file(uploaded_file):
    if uploaded_file is not None:
        raw_text = get_pdf_text(uploaded_file)
            
        # Split text into chunks
        text_splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            is_separator_regex=False,
        )
        all_splits = text_splitter.create_documents([raw_text])
        
        print("💡 The document has been split into " + str(len(all_splits)) + " text segments.")
        
        # Create vector store
        vectorstore = FAISS.from_documents(
            documents=all_splits, 
            embedding=OpenAIEmbeddings()
        )
                
        return vectorstore, raw_text
    return None


# ========== Function: Generate Response (RAG) ==========
def generate_response(query_text, vectorstore, callback):
    docs_list = vectorstore.similarity_search(query_text, k=3)
    docs = ""
    for i, doc in enumerate(docs_list):
        docs += f"【Reference Section {i+1}】:\n{doc.page_content}\n\n"
        
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True, callbacks=[callback])
    
    rag_prompt = [
        SystemMessage(content="You are an academic assistant specializing in Financial Theory. "
                              "Answer questions clearly, concisely, and based on the provided reference materials."),
        HumanMessage(content=f"Question: {query_text}\n\nReference Materials:\n{docs}")
    ]
    
    response = llm.invoke(rag_prompt)
    return response.content


# ========== Function: Summarize Document ==========
def generate_summarize(raw_text, callback):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True, callbacks=[callback])
    rag_prompt = [
        SystemMessage(content="Summarize the following financial theory document into structured learning notes, "
                              "including key concepts, models, assumptions, and conclusions."),
        HumanMessage(content=raw_text)
    ]
    response = llm.invoke(rag_prompt)
    return response.content


# ========== Streamlit UI ==========
st.set_page_config(page_title="💡 Financial Theory Study Assistant", layout="wide")
st.title("💡 Financial Theory RAG Chatbot")

st.markdown("""
This chatbot is designed to assist **Finance and Economics students** in understanding and analyzing academic materials.  
Upload your **Financial Theory-related PDF file** (e.g., lecture notes, papers, or textbooks) and start asking questions.
""")

# File upload
uploaded_file = st.file_uploader("📄 Upload your Financial Theory PDF file", type=["pdf"])

if uploaded_file:
    vectorstore, raw_text = process_uploaded_file(uploaded_file)
    if vectorstore:
        st.session_state["vectorstore"] = vectorstore
        st.session_state["raw_text"] = raw_text
        
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        ChatMessage(role="assistant", content="Hello! 💡 Please upload a Financial Theory PDF. "
                                              "I can help you summarize or answer questions about it.")
    ]

# Display chat history
for msg in st.session_state.messages:
    st.chat_message(msg.role).write(msg.content)
    
# Chat input
if prompt := st.chat_input("Ask a question or type 'summarize' to generate structured notes:"):
    st.session_state.messages.append(ChatMessage(role="user", content=prompt))
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        stream_handler = StreamHandler(st.empty())
        
        if prompt.lower() in ["summarize", "summary", "요약", "总结"]:
            response = generate_summarize(st.session_state["raw_text"], stream_handler)
        else:
            response = generate_response(prompt, st.session_state["vectorstore"], stream_handler)

        st.session_state["messages"].append(ChatMessage(role="assistant", content=response))