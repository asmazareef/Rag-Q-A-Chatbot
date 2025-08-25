import os ## Access environment variables and file path
import time ## used to work with time related functions 
import tempfile ## to create temporary files and directories
import streamlit as st ## Streamlit for UI
from dotenv import load_dotenv ## used to load environment variables from .env file into system's environment

## Langchain core classes and utilities

from langchain_community.chat_message_histories import ChatMessageHistory ## used to store and manage chat history
from langchain_core.runnables.history import RunnableWithMessageHistory ## To wrap a chain or model persist message history per session
## A structure to define prompts for chat models
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder ## MessagesPlaceholder(A placeholder to insert previous messages into the prompt)

## langchain LLM and chaining utilities
from langchain_groq import ChatGroq ## Run chat/completion models using Groq in LangChain
from langchain.chains.combine_documents import create_stuff_documents_chain ## Creates a simple QA chain by stuffing documents into a single prompt
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
## text spliting and embeddings

from langchain.text_splitter import RecursiveCharacterTextSplitter ## a smart tool to split longer text into smaller chunks
from langchain_huggingface import HuggingFaceEmbeddings ## convert text into vector embeddings using models from huggingface

## vector store

from langchain_chroma import Chroma ## stores and searches embeddings
from langchain_community.document_loaders import PyPDFLoader ## PDF file loader(loads a single PDF into a DOC)

# loading environment variables (HF_TOKEN, GROQ_API_KEY)
load_dotenv()

#streamlit page setup

st.set_page_config( 
    page_title= " 📄 RAG Q&A with PDF & Chat History", ## set the title shown in the browser tab
    layout= "wide", ## set the page width layout
    initial_sidebar_state= "expanded" ## shows the sidebar when the app loads
)

st.title("📄 RAG Q&A with PDF uploades and chat history") ## title on web page

st.sidebar.header(" 👨‍🔧Configuration") 
st.sidebar.write(
    " - Enter your Groq API Key \n"
    " - Upload PDFs on the main page \n"
    " - Ask questions and see chat history"
)

## API Keys & embedding setups

api_key = st.sidebar.text_input("Groq Api Key", type="password")
os.environ["HF_TOKEN"]= os.getenv("HF_TOKEN","")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# only proceed if the user has entered their user Groq key

if not api_key:
    st.warning("🔑 Please enter your GROQ API Key in the sidebar to continue.")
    st.stop()

## instantiate the Groq LLM 

llm = ChatGroq(groq_api_key = api_key, model_name="gemma2-9b-it")

## file uploader

uploaded_files = st.file_uploader(
    "📂 Choose PDF file(s)",
    type="pdf",
    accept_multiple_files=True
)

# A placeholder to collect all documents

all_docs =[]

if uploaded_files:
    # show progress spinner while loading
    with st.spinner("🔄 Loading and splitting PDFs...."):
        for pdf in uploaded_files:
            #write to a temp files so PyPDFloader can read it
            with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as tmp:
                tmp.write(pdf.getvalue())  #Writes the binary content of the uploaded PDF into the temporary file.
                pdf_path = tmp.name

            # load the pdf into a list of document objects
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            all_docs.extend(docs)

# splits docs into chunks for embeddings

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap= 150
)
splits = text_splitter.split_documents(all_docs)

st.write(f"Loaded {len(all_docs)} documents, produced {len(splits)} chunks.")

if not splits:
    st.warning("No text chunks found - please upload at least one valid PDF")
    st.stop()


## Build or load the chroma vector store

@st.cache_resource(show_spinner=False)

def get_vectorstore(_splits):

    return Chroma.from_documents(
        _splits,
        embedding=embeddings,
        persist_directory="./chroma_index"
    )

vectorstore = get_vectorstore(splits)
retriever = vectorstore.as_retriever()

## Build a history_aware retriver that uses past chat to refine searches

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", "Given the chat history and the latest user question,decide what to retrieve."),
    MessagesPlaceholder("chat_history"),
    ("human","{input}")
])

history_aware_retriever = create_history_aware_retriever(
    llm,
    retriever,
    contextualize_q_prompt 
)

##  QA Chain: "stuff" all retrieved docs into the LLM

qa_prompt = ChatPromptTemplate.from_messages([
     ("system", "You are an assistant.Use the retrieved context to answer."
     "If you don't know, say so. Keep it under three sentences. \n\n{context}" ),
    MessagesPlaceholder("chat_history"),
    ("human","{input}")

])

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever,question_answer_chain)

## Session state for chat history

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

def get_history(session_id: str):
    "Retriever or initialize chat history for a session"
    if session_id not in st.session_state.chat_history:
        st.session_state.chat_history[session_id] = ChatMessageHistory()
    return st.session_state.chat_history[session_id]


## wrap the rag chain so it automatically logs history

conversational_rag = RunnableWithMessageHistory(
    rag_chain,
    get_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)


## chat UI 
## let user pick their session
session_id = st.text_input("🆔 session ID", value="default_session")
## streamlit new chat box
user_question = st.chat_input("✍🏻 Your question comes here")

if user_question:
    history = get_history(session_id)
    result = conversational_rag.invoke(
        {"input":user_question},
        config={"configurable":{"session_id":session_id}}

    )

    answer = result["answer"]

## Display in streamlit new chat formate
## Display in a chat bubble UI 
    st.chat_message("user").write(user_question)
    st.chat_message("assistant").write(answer)

## Show full history below
    with st.expander("📖 full chat history"):
        for msg in history.messages:
            role = getattr(msg,"role",msg.type) # human and assistant
            content = msg.content # actual text
            st.write(f"**{role.title()}:**{content}")
else:
    st.info("ℹ️ upload one or more PDFs to begin")


