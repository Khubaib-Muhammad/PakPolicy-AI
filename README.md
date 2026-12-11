# 🇵🇰 PakPolicy AI
### Pakistan's Policy & Rights Intelligence Assistant

**An AI-powered Retrieval-Augmented Generation (RAG) application that makes Pakistan's constitutional, higher education, and national education policy documents easier to explore and understand.**

[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Live%20Demo-PakPolicy%20AI-yellow)](https://huggingface.co/spaces/khubaib1111/PakPolicy-AI)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.33.0-orange.svg)](https://www.gradio.app/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

## 📌 Overview

PakPolicy AI is a document-grounded conversational assistant designed to help users explore important Pakistani policy and constitutional documents through natural-language questions.

Instead of manually searching lengthy PDF documents, users can ask questions and receive AI-generated responses based on relevant passages retrieved from the document collection.

The application combines **Retrieval-Augmented Generation (RAG)**, semantic embeddings, vector similarity search, and Google's Gemini API to produce contextual answers with document and page references.

## ✨ Key Features

- **Natural Language Question Answering:** Ask questions in everyday language.
- **Document-Based Responses:** Retrieve relevant information from indexed policy documents.
- **Semantic Search:** Find conceptually relevant passages using Sentence Transformers.
- **FAISS Vector Database:** Efficient similarity search over document embeddings.
- **Source References:** Display retrieved document names and page numbers.
- **Gemini-Powered Generation:** Generate structured answers using retrieved context.
- **Interactive Interface:** Chat through a Gradio web application.
- **Cloud Deployment:** Accessible through Hugging Face Spaces.

## 📚 Supported Documents

The initial knowledge base includes:

| Document | Description |
|---|---|
| Constitution of Pakistan (2024 edition in project dataset) | Constitutional provisions and fundamental rights |
| HEC Undergraduate Education Policy | Higher education framework and undergraduate education |
| National Education Policy 2009 | National education objectives and policy direction |

*The document collection can be expanded by adding and processing additional relevant sources.*

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Policy PDF Documents] --> B[Document Extraction]
    B --> C[Text Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[FAISS Vector Database]

    F[User Question] --> G[Query Embedding]
    G --> H[Semantic Retrieval]
    E --> H

    H --> I[Top-K Relevant Chunks]
    I --> J[Context Construction]
    J --> K[Gemini API]
    K --> L[Generated Answer + Sources]
    L --> M[Gradio Chat Interface]
```

## 🔄 RAG Pipeline

The application follows these major stages:

**1. Document Extraction**

PDF documents are processed using PyMuPDF to extract their textual content and page information.

**2. Text Chunking**

Extracted text is divided into smaller overlapping chunks to preserve contextual continuity.

Current configuration:

- Chunk size: 1,000 characters
- Chunk overlap: 200 characters

**3. Embedding Generation**

Each text chunk is converted into a numerical vector using:

`sentence-transformers/all-MiniLM-L6-v2`

Embedding dimension: 384.

**4. Vector Database**

FAISS stores the generated embeddings and performs similarity-based retrieval.

The project uses normalized embeddings with an inner-product similarity index.

**5. Context Retrieval**

For each user question, the retriever identifies the five most relevant document chunks.

**6. Answer Generation**

The retrieved passages are passed as context to Google's Gemini API. The model is instructed to answer using the supplied documents, avoid unsupported claims, and identify source documents and page numbers.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Document Processing | PyMuPDF |
| Text Processing | LangChain Text Splitters |
| Embedding Model | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Numerical Processing | NumPy |
| Generative AI | Google Gemini API |
| User Interface | Gradio |
| Environment Management | python-dotenv |
| Deployment | Hugging Face Spaces |
| Large File Storage | Git Xet |

## 📂 Project Structure

```text
PakPolicy-AI/
│
├── data/
│   ├── raw/
│   │   ├── Constitution_Pakistan_2024.pdf
│   │   ├── HEC_UG_2023.pdf
│   │   └── National_Education_Policy_2009.pdf
│   │
│   └── processed/
│       ├── documents.json
│       └── chunks.json
│
├── vectorstore/
│   ├── embeddings.npy
│   ├── metadata.json
│   └── policy_index.faiss
│
├── src/
│   ├── document_loader.py
│   ├── text_chunker.py
│   ├── embedder.py
│   ├── vector_database.py
│   ├── retriever.py
│   ├── generator.py
│   └── test_gemini.py
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Khubaib-Muhammad/PakPolicy-AI.git
cd PakPolicy-AI
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Obtain an API key through [Google AI Studio](https://aistudio.google.com/).

**Security:** Never commit your `.env` file or expose your API key publicly.

### 5. Run the application

```bash
python app.py
```

Open the local Gradio URL displayed in your terminal.

## 🚀 Live Demo

Try PakPolicy AI directly through Hugging Face Spaces:

**[Launch PakPolicy AI →](https://huggingface.co/spaces/khubaib1111/PakPolicy-AI)**

Example questions:

- What fundamental rights are protected by the Constitution of Pakistan?
- What are the objectives of higher education in Pakistan?
- What does the National Education Policy 2009 say about education quality?
- What does the Constitution say about equality before the law?

## 🔐 Configuration and Security

- Store API credentials in environment variables.
- Keep `.env` excluded from Git.
- Do not expose private API keys in source code.
- Verify important legal and policy information against original documents.

## ⚠️ Limitations

- Responses depend on the quality and coverage of the indexed documents.
- Retrieval may occasionally return passages that are related but not sufficient to answer a question.
- Generated responses may contain inaccuracies and should be independently verified.
- Page references should be checked against the original PDF editions.
- This project is an informational research assistant, not a substitute for professional legal advice.

## 🔮 Future Improvements

- Expand the knowledge base with additional Pakistani laws and policies.
- Improve retrieval using hybrid search and reranking.
- Introduce more precise citation and source highlighting.
- Support multilingual queries, including Urdu.
- Add document upload functionality.
- Implement retrieval evaluation and answer-grounding metrics.
- Develop document filtering and category-based search.

## 👨‍💻 Author

**Khubaib Muhammad**

AI Undergraduate | Machine Learning & Generative AI Enthusiast

- GitHub: [Khubaib-Muhammad](https://github.com/Khubaib-Muhammad)
- Project: [PakPolicy AI](https://github.com/Khubaib-Muhammad/PakPolicy-AI)
- Live Application: [Hugging Face Spaces](https://huggingface.co/spaces/khubaib1111/PakPolicy-AI)

---

## 📄 License

This project is licensed under the MIT License, subject to the inclusion of a corresponding `LICENSE` file.

---

**Built to make Pakistan's policy and constitutional knowledge more accessible through AI.** 🇵🇰
