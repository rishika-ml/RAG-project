
import streamlit as st
import uuid
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


# --------------------------------------------------
# 1. INITIAL SETUP
# --------------------------------------------------

load_dotenv()

groq_api_key = None
try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    groq_api_key = os.getenv("GROQ_API_KEY")

if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
DB_DIR = BASE_DIR / "chroma-db"

UPLOAD_DIR.mkdir(exist_ok=True)
DB_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="PDF Book Chatbot",
    page_icon="📚",
    layout="centered"
)


# --------------------------------------------------
# 2. CUSTOM CSS - DARK CHATGPT STYLE
# --------------------------------------------------

st.markdown("""
<style>

    /* Main application */
    .stApp {
        background-color: #121212;
        color: #EAEAEA;
    }

    /* Main content */
    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Main heading */
    .main-title {
        text-align: center;
        font-size: 34px;
        font-weight: 700;
        color: #F5F5F5;
        margin-bottom: 8px;
    }

    .subtitle {
        text-align: center;
        color: #A8A8A8;
        font-size: 15px;
        margin-bottom: 35px;
    }

    /* Section headings */
    .section-heading {
        font-size: 17px;
        font-weight: 600;
        color: #F0F0F0;
        margin-bottom: 12px;
    }

    /* File uploader */
    div[data-testid="stFileUploader"] {
        border: 1px dashed #555555;
        border-radius: 12px;
        padding: 15px;
        background-color: #1E1E1E;
        color: #EAEAEA;
    }

    div[data-testid="stFileUploader"] label,
    div[data-testid="stFileUploader"] span,
    div[data-testid="stFileUploader"] small {
        color: #D6D6D6 !important;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 9px;
        height: 43px;
        font-weight: 600;
        border: 1px solid #555555;
        background-color: #EAEAEA;
        color: #171717;
        width: 100%;
    }

    .stButton > button:hover {
        background-color: #CCCCCC;
        color: #000000;
    }

    /* Chat messages */
    div[data-testid="stChatMessage"] {
        background-color: transparent;
        border: none;
        padding: 15px 5px;
        color: #EAEAEA;
    }

    /* Chat text */
    div[data-testid="stChatMessage"] p,
    div[data-testid="stChatMessage"] li {
        color: #EAEAEA;
    }

    /* Chat input */
    div[data-testid="stChatInput"] {
        border-radius: 15px;
        background-color: #1E1E1E;
        border: 1px solid #444444;
    }

    div[data-testid="stChatInput"] textarea {
        color: #F5F5F5 !important;
        background-color: #1E1E1E !important;
    }

    div[data-testid="stChatInput"] textarea::placeholder {
        color: #999999 !important;
    }

    /* Divider */
    hr {
        border-color: #383838;
    }

    /* Captions */
    .stCaption,
    [data-testid="stCaptionContainer"] {
        color: #AFAFAF !important;
    }

    /* General text */
    .stMarkdown p,
    .stMarkdown li {
        color: #EAEAEA;
    }

    /* Success and info messages */
    div[data-testid="stAlert"] {
        background-color: #202020;
        color: #EAEAEA;
        border-radius: 10px;
    }

    /* Hide Streamlit branding */
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD MODELS
# --------------------------------------------------

if not groq_api_key:
    st.error(
        "GROQ_API_KEY is not configured. Add it to Streamlit Secrets "
        "before using the chatbot."
    )
    st.stop()


@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0
    )


embedding_model = load_embedding_model()
model = load_llm()


# --------------------------------------------------
# 4. PROMPT TEMPLATE
# --------------------------------------------------

template = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful PDF book assistant.

        Answer the user's question using only the
        information provided in the context.

        If the answer is not available in the PDF,
        say: "I could not find the answer in the document."

        Do not make up information.
        """
    ),
    (
        "human",
        """Context:
        {context}

        Question:
        {question}"""
    )
])


# --------------------------------------------------
# 5. SESSION STATE
# --------------------------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


# --------------------------------------------------
# 6. MAIN HEADING
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📚 PDF Book Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload your book or PDF and chat with its contents.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# 7. PDF UPLOAD SECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Upload your book or PDF</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    label_visibility="collapsed"
)

if uploaded_file is not None:

    st.caption(f"Selected file: {uploaded_file.name}")

    if st.button("Create Vector Database"):

        try:
            with st.spinner("Creating vector database..."):

                file_id = str(uuid.uuid4())

                pdf_path = UPLOAD_DIR / f"{file_id}.pdf"

                with open(pdf_path, "wb") as file:
                    file.write(uploaded_file.getvalue())

                # Load PDF
                loader = PyPDFLoader(str(pdf_path))
                docs = loader.load()

                if not docs or not any(
                    doc.page_content.strip() for doc in docs
                ):
                    st.error(
                        "No readable text found in this PDF. "
                        "Please upload a text-based PDF."
                    )
                    st.stop()

                # Split PDF into chunks
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(docs)

                # Create separate vector database
                db_path = DB_DIR / file_id

                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embedding_model,
                    persist_directory=str(db_path),
                    collection_name="pdf_collection"
                )

                st.session_state.vectorstore = vectorstore
                st.session_state.uploaded_filename = uploaded_file.name

                # Clear previous chat
                st.session_state.messages = []

            st.success(
                "Your PDF is ready! You can start asking questions."
            )

        except Exception as e:
            st.error(f"Something went wrong: {e}")


# --------------------------------------------------
# 8. CHAT SECTION
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">'
    'Ask a question from your book or PDF'
    '</div>',
    unsafe_allow_html=True
)

if st.session_state.vectorstore is None:

    st.markdown(
        "<p style='color:#AFAFAF; text-align:center; padding:35px 0;'>"
        "Your conversation will appear here after you upload and "
        "process a PDF."
        "</p>",
        unsafe_allow_html=True
    )

else:

    st.caption(
        f"Currently chatting with: "
        f"{st.session_state.uploaded_filename}"
    )

    # Display previous chat messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    query = st.chat_input("Ask anything about your PDF...")

    if query:

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                # Retrieve relevant chunks
                retriever = st.session_state.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 2,
                        "fetch_k": 10,
                        "lambda_mult": 0.5
                    }
                )

                docs = retriever.invoke(query)

                # Prepare context
                context = "\n\n".join(
                    [
                        f"[Page {doc.metadata.get('page', 0) + 1}]\n"
                        f"{doc.page_content}"
                        for doc in docs
                    ]
                )

                # Create prompt
                prompt = template.invoke({
                    "context": context,
                    "question": query
                })

                # Generate answer
                response = model.invoke(prompt)

                answer = response.content

                st.markdown(answer)

                # Display source pages
                if docs:

                    pages = sorted({
                        doc.metadata.get("page", 0) + 1
                        for doc in docs
                    })

                    st.caption(
                        "Source pages: " +
                        ", ".join(map(str, pages))
                    )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
