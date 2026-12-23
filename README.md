
# 📚 PDF Book Chatbot – RAG Based AI Application

An AI-powered PDF chatbot that allows users to upload any text-based PDF book or document and ask questions about its content. Built using **Retrieval-Augmented Generation (RAG)**, LangChain, Hugging Face, ChromaDB, Groq LLM, and Streamlit.

🌐 **Live Application:** https://rishika-ml-rag-project-app-a04kp4.streamlit.app/

---

## 🚀 Overview

PDF Book Chatbot is an interactive AI application that makes reading and understanding lengthy PDF documents easier.

Users can upload their own PDF documents, create a vector database from the document, and ask questions through a conversational interface.

The application retrieves relevant information from the uploaded PDF and uses a Large Language Model (LLM) to generate context-based answers.

It follows a Retrieval-Augmented Generation (RAG) architecture to provide answers grounded in the uploaded document rather than relying entirely on the LLM's pre-trained knowledge.

---

## ✨ Features

- **PDF Upload:** Upload your own PDF books or documents.
- **Text Extraction:** Extract text from PDF files using PyPDFLoader.
- **Text Chunking:** Split extracted text into smaller chunks using Recursive Character Text Splitter.
- **Embedding Generation:** Convert text chunks into numerical vector representations using Hugging Face embeddings.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Semantic Search:** Retrieve relevant document chunks based on user queries using MMR search.
- **AI-Powered Responses:** Generate context-aware answers using Groq LLM.
- **Interactive Chat Interface:** Ask multiple questions and maintain conversational history.
- **Source References:** Display the PDF page numbers used to retrieve relevant information.
- **Dark Theme UI:** Clean and user-friendly interface built with Streamlit.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Frontend and web application |
| LangChain | RAG pipeline and component integration |
| PyPDFLoader | PDF document loading and text extraction |
| RecursiveCharacterTextSplitter | Text chunking |
| Hugging Face | Text embedding generation |
| all-MiniLM-L6-v2 | Sentence embedding model |
| ChromaDB | Vector database |
| Groq API | LLM inference and answer generation |
| ChatGroq | LangChain integration for Groq |
| python-dotenv | Environment variable management |

---

## 🧠 How It Works – RAG Architecture

The application follows these steps:

1. **PDF Upload:** The user uploads a PDF document through the Streamlit interface.
2. **Document Loading:** PyPDFLoader extracts text and metadata from the PDF.
3. **Text Splitting:** RecursiveCharacterTextSplitter divides the document into smaller chunks.
4. **Embedding Generation:** Hugging Face's `all-MiniLM-L6-v2` model converts each chunk into vector embeddings.
5. **Vector Storage:** ChromaDB stores the generated embeddings.
6. **Query Processing:** The user submits a question through the chat interface.
7. **Semantic Retrieval:** The retriever searches for relevant chunks using Maximal Marginal Relevance (MMR).
8. **Context Preparation:** Retrieved chunks are combined and passed to the LLM.
9. **Answer Generation:** Groq LLM generates an answer using the retrieved document context.
10. **Response Display:** The answer and relevant source page numbers are displayed in the chat interface.

### Architecture Diagram

```text
       User
        |
        v
   Upload PDF
        |
        v
    PyPDFLoader
        |
        v
  Text Extraction
        |
        v
  Text Chunking
        |
        v
 Hugging Face Embeddings
        |
        v
     ChromaDB
        |
        |
        v
   User Question
        |
        v
   MMR Retriever
        |
        v
 Relevant Text Chunks
        |
        v
  Context + Question
        |
        v
     Groq LLM
        |
        v
   AI Generated Answer
        |
        v
  Streamlit Chat UI
```

---

## 📂 Project Structure

```text
PDF-Book-Chatbot/
│
├── app.py
│
├── create_database.py
│
├── main.py
│
├── requirements.txt
│
├── .env
│
├── .gitignore
│
├── uploads/
│
├── chroma-db/
│
└── document loaders/
    └── Resume_Per.pdf
```

**Note:** The `create_database.py` and `main.py` files were used during the initial backend development and testing. The deployed Streamlit application handles PDF uploading, database creation, retrieval, and question answering through `app.py`.

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the project directory

```bash
cd YOUR_REPOSITORY
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```bash
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Groq API Key

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/keys

### 7. Run the application

```bash
streamlit run app.py
```

The application will open locally at:

```text
http://localhost:8501
```

---

## 💬 How to Use

1. Open the [PDF Book Chatbot](https://rishika-ml-rag-project-app-a04kp4.streamlit.app/).
2. Upload a PDF book or document.
3. Click on **Create Vector Database**.
4. Wait until the PDF has been processed successfully.
5. Enter your question in the chat input.
6. Get an AI-generated answer based on the uploaded PDF.
7. Continue asking questions about the document.

---

## 🔑 Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key required for Groq LLM access |

**Security:** Never upload your `.env` file or expose your API key in a public repository. For Streamlit Community Cloud, configure the key through the application's Secrets settings.

---

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

🔗 **Live Demo:** https://rishika-ml-rag-project-app-a04kp4.streamlit.app/

---

## ⚠️ Limitations

- The current PDF loader extracts embedded text and does not perform OCR on scanned image-only PDFs.
- Answer quality depends on the extracted document text and retrieved chunks.
- The application requires an active Groq API key.
- Uploaded PDFs and vector databases are stored in the application's local runtime storage, which may be temporary on the cloud deployment environment.

---

## 👩‍💻 Author

**Rishika Mandal**

- GitHub: https://github.com/rishika-ml
- LinkedIn: https://www.linkedin.com/in/rishika-mandal-4b5ba536/

---

⭐ If you find this project interesting, consider giving the repository a star!
