🎓 AI Agent for Answer Sheet Evaluation

An intelligent automated grading system that evaluates student answer sheets against reference answer keys using a Retrieval-Augmented Generation (RAG) pipeline. Built with Groq LLM, ChromaDB vector store, and Sentence Transformers, this agent provides accurate, keyword-aware, and context-driven scoring with constructive student feedback.

---

📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Basic Usage](#basic-usage)
  - [PDF-Based Evaluation](#pdf-based-evaluation)
- [Grading Logic](#grading-logic)
- [Project Structure](#project-structure)
- [Classes & Components](#classes--components)
- [Sample Output](#sample-output)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)

---

Overview

This project implements an **agentic AI evaluation pipeline** that automates the grading of student answer sheets. Instead of simple string matching, it uses semantic similarity and LLM-based reasoning to understand whether a student's answer captures the required concepts — even when phrased differently from the reference answer key.

The agent supports:
- Plain-text answer registration and evaluation
- **PDF ingestion** for both answer keys and student answer sheets
- Structured keyword extraction from reference answers
- Semantic retrieval using ChromaDB vector search
- LLM-powered qualitative evaluation via Groq (Llama 3.1)
- Automated mark calculation and feedback generation
- Comprehensive evaluation report generation

---

Features

- ✅ **Semantic Understanding** — Uses vector embeddings to measure conceptual similarity, not just keyword matching
- ✅ **LLM Evaluation** — Groq-powered Llama 3.1 model analyzes answers holistically
- ✅ **Keyword Extraction** — Automatically identifies key concepts from answer keys
- ✅ **PDF Support** — Ingests question papers, answer keys, and student answers from PDF files
- ✅ **Chunked RAG Pipeline** — Splits long documents into overlapping chunks for accurate retrieval
- ✅ **Transparent Grading** — Reports keywords found, keywords missing, similarity scores, and content quality
- ✅ **Constructive Feedback** — Generates actionable feedback for each student answer
- ✅ **Multi-Question Support** — Register and evaluate multiple questions in a single session
- ✅ **Detailed Reports** — Outputs formatted evaluation summaries with totals and percentages

---

Architecture


┌─────────────────────────────────────────────────────────┐
│              Answer Sheet Evaluation Agent               │
│                                                         │
│  ┌─────────────┐    ┌──────────────┐    ┌────────────┐  │
│  │  PDF/Text   │───▶│ Text Chunker │───▶│  ChromaDB  │  │
│  │   Input     │    │  (350 tok,   │    │  Vector    │  │
│  │             │    │  150 overlap)│    │   Store    │  │
│  └─────────────┘    └──────────────┘    └─────┬──────┘  │
│                                               │          │
│  ┌─────────────┐    ┌──────────────┐    ┌─────▼──────┐  │
│  │   Report    │◀───│    Marks     │◀───│  Semantic  │  │
│  │  Generator  │    │  Calculator  │    │  Retrieval │  │
│  └─────────────┘    └──────┬───────┘    └─────┬──────┘  │
│                             │                  │          │
│                      ┌──────▼──────────────────▼──────┐  │
│                      │       Groq LLM (Llama 3.1)     │  │
│                      │   Keyword Extraction + Scoring  │  │
│                      └────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘

Pipeline Flow:

1. Registration Phase — Answer keys are chunked and embedded into ChromaDB; keywords are auto-extracted via LLM
2. Retrieval Phase — Student answer is used as a query to fetch the most semantically relevant reference chunks
3. Evaluation Phase — Groq LLM evaluates the student answer against retrieved context and keywords
4. Scoring Phase — Marks are calculated based on keyword coverage and semantic similarity
5. Reporting Phase — A formatted report is generated with scores, feedback, and summaries

---

Tech Stack

| Component | Technology |
|---|---|
| LLM | Groq API — `llama-3.1-8b-instant` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | ChromaDB (in-memory) |
| PDF Extraction | pdfplumber |
| Orchestration | Python (dataclasses, custom agent) |
| Environment | Google Colab |

---

 Prerequisites

- Python 3.8+
- A [Groq API key](https://console.groq.com/) (free tier available)
- Google Colab (recommended) or a local Python environment
- PDF files for question papers, answer keys, and student answers (for PDF mode)

---

Installation

Run the following in your Colab notebook or terminal:

```bash
pip install groq faiss-cpu sentence-transformers pdfplumber python-dotenv langchain chromadb
```

Or install individually:

```bash
pip install groq
pip install faiss-cpu
pip install python-dotenv
pip install sentence-transformers
pip install pdfplumber
pip install langchain
pip install chromadb
```

---

Configuration

All key parameters are centralised in the `Config` dataclass:

```python
@dataclass
class Config:
    CHUNK_SIZE = 350            # Target tokens per document chunk
    OVERLAP_SIZE = 150          # Overlap tokens between chunks
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "llama-3.1-8b-instant"
    LLM_TEMPERATURE = 0.3       # Lower = more deterministic grading
    MAX_TOKENS = 500            # Max tokens for LLM evaluation response
    SIMILARITY_THRESHOLD = 0.6  # Minimum similarity for relevance
    FULL_MARK_THRESHOLD = 0.85  # Similarity threshold for full marks
    HALF_MARK_THRESHOLD = 0.60  # Similarity threshold for partial marks
```

API Key Setup (Google Colab):

```python
from google.colab import userdata
# Store your Groq API key as 'groq_API' in Colab Secrets
```

API Key Setup (Local Environment):

```python
import os
os.environ['GROQ_API_KEY'] = 'your-groq-api-key-here'
```

---

Usage

Basic Usage

```python
# 1. Initialize the agent
agent = AnswerSheetEvaluationAgent()

# 2. Register a question with its answer key
agent.register_question(
    question_id="Q1",
    question_text="Explain the process of photosynthesis.",
    answer_key="""Photosynthesis is the process by which green plants convert 
    sunlight into food. Chlorophyll in the leaves absorbs light energy. 
    Carbon dioxide from the air and water from the soil are combined using 
    this energy to produce glucose and oxygen...""",
    max_marks=10
)

# 3. Evaluate a student's answer
evaluation = agent.evaluate_student_answer(
    question_id="Q1",
    student_answer="Plants use sunlight and chlorophyll to make glucose from CO2 and water."
)

print(f"Marks: {evaluation['marks_awarded']}/{evaluation['max_marks']}")
print(f"Feedback: {evaluation['feedback']}")

# 4. Generate a full report
report = agent.generate_report(topic="Biology Exam", include_details=True)
print(report)
```

PDF-Based Evaluation

```python
import pdfplumber

def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

# Extract text from PDFs
question_text   = extract_text_from_pdf("/content/question.pdf")
answer_key_text = extract_text_from_pdf("/content/answer_key.pdf")
student_answer  = extract_text_from_pdf("/content/student_answer.pdf")

# Initialize and evaluate
agent = AnswerSheetEvaluationAgent()
agent.register_question("Q1_PDF", question_text, answer_key_text, max_marks=10)
evaluation = agent.evaluate_student_answer("Q1_PDF", student_answer)

report = agent.generate_report(topic="Exam from PDFs", include_details=True)
print(report)
```

---
Grading Logic

Marks are calculated by `_calculate_marks()` using a three-tier system:

| Condition | Marks Awarded |
|---|---|
| Similarity ≥ 85% **AND** keyword coverage ≥ 70% | Full marks |
| Similarity ≥ 60% **OR** keyword coverage ≥ 50% | Partial marks (50% base + weighted bonus) |
| Similarity < 60% **AND** keyword coverage < 50% | Minimal marks (up to 30% based on keyword coverage) |

Formula for partial marks:
```
marks = (max_marks × 0.5) + (keyword_coverage / 100) × (max_marks × 0.5)
```

Formula for minimal marks:
```
marks = (keyword_coverage / 100) × (max_marks × 0.3)
```

---

Project Structure


Ai_agent_for_answer_sheet_evaluation.ipynb
│
├── Config                          # Centralised configuration parameters
├── TokenCounter                    # Token estimation utilities
├── TextChunker                     # Document chunking with overlap
├── EmbeddingManager                # Sentence-transformer embedding wrapper
├── GroqLLMManager                  # Groq API interaction & keyword extraction
│   ├── evaluate_answer()           # LLM-based qualitative evaluation
│   └── extract_keywords()          # Keyword extraction from answer keys
├── AnswerSheetEvaluationAgent      # Main orchestrator
│   ├── register_question()         # Register Q&A pairs in vector store
│   ├── evaluate_student_answer()   # Full evaluation pipeline
│   ├── _calculate_marks()          # Scoring logic
│   ├── _generate_feedback()        # Student feedback generation
│   └── generate_report()           # Comprehensive report output
├── extract_text_from_pdf()         # PDF text extraction utility
├── demo_evaluation()               # Text-based demo
└── demo_evaluation_with_pdf()      # PDF-based demo

---

 Classes & Components

### `Config`
Centralises all tunable hyperparameters for chunking, embedding, LLM behaviour, and grading thresholds.

### `TextChunker`
Splits answer key text into overlapping sentence-boundary-aware chunks to preserve context during retrieval. Uses a sliding window approach with configurable chunk size and overlap.

### `EmbeddingManager`
Wraps `SentenceTransformer` to produce dense vector embeddings for both answer keys and student responses. Reports embedding dimensionality on load.

### `GroqLLMManager`
Handles all Groq API calls:
- `extract_keywords()` — Prompts the LLM to identify 5–10 essential concepts from an answer key
- `evaluate_answer()` — Sends a structured evaluation prompt and parses the JSON response containing keyword coverage, content quality, similarity score, and suggested marks

### `AnswerSheetEvaluationAgent`
The main orchestrator that ties all components together. Uses two separate ChromaDB collections — one for answer key chunks and one for student answer chunks — enabling precise per-question vector retrieval.

---

Sample Output


======================================================================
ANSWER SHEET EVALUATION REPORT
======================================================================
Topic: Biology Assessment - Cell Biology
Total Questions: 2
======================================================================

──────────────────────────────────────────────────────────────────────
QUESTION 1: Q1
──────────────────────────────────────────────────────────────────────

📋 Question:
Describe the structure and function of mitochondria.

📝 Student Answer:
Mitochondria are the powerhouse of the cell. They produce ATP through
cellular respiration using oxygen...

✓ Keywords Found: ATP, cellular respiration, mitochondria, energy, oxygen
✗ Keywords Missing: cristae, inner membrane
💬 Content Quality: GOOD
📊 Similarity Score: 78.50%

⭐ MARKS: 7.5/10
📝 Feedback: Content Quality: GOOD. Good: Identified 5 key concepts.
             To Improve: Consider including cristae, inner membrane. Mark: 7.5/10

======================================================================
TOTAL MARKS: 15.5/20 (77.5%)
======================================================================


---
Limitations

- In-memory ChromaDB — Vector store does not persist between sessions; collections must be re-populated on each run
- Google Colab dependency — API key retrieval uses `google.colab.userdata`; needs adaptation for local/production use
- PDF quality — Text extraction quality depends on PDF type; scanned or image-based PDFs without OCR will not extract correctly
- Token estimation — `TokenCounter` uses a word-count approximation rather than a true tokeniser, which may cause slight chunk size variance
- Single-model LLM — Currently hardcoded to `llama-3.1-8b-instant`; larger models may improve evaluation accuracy
- No persistence — Evaluation results are stored in memory only for the duration of the session

---

