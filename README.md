# GeneralMedicoAI

GeneralMedicoAI is a medical research assistant. You ask a medical question, it searches research papers on PubMed, and it writes an answer with PMID references. It can also read PDF files that you upload.

> **Important:** This is a study and research project. It is not medical advice. Answers and references can be wrong. Always check the original papers and ask a doctor.

## Problem statement

Medical information is spread across a very large number of research papers. Reading and comparing them takes a lot of time. General AI chatbots can answer quickly, but they may give answers without showing where the information came from.

This project aims to answer medical questions using real research papers and uploaded PDFs, and to show the references so the reader can check them.

## What we achieved

- Built a medical question-answering app that uses PubMed research and gives PMID references.
- Added PDF upload, questions and delete.
- Separated the app into a Streamlit frontend and a FastAPI backend.
- Added evaluation pages, including precision, recall and F1.
- Designed a clean black and white screen.
- Reduced memory use by running the embedding model with ONNX instead of PyTorch.
- Kept the `.env` key file out of GitHub.
- Put the app online with Streamlit Community Cloud.

## What it can do

| Module | What it does |
|---|---|
| AI Medical Assistant | Answers medical questions with PubMed references |
| Medical Research | Searches PubMed and saves articles for later use |
| Evidence Explorer | Shows the text passages used for an answer |
| Medical PDF Intelligence | Upload a PDF, ask questions about it, delete it |
| Clinical Evidence Comparison | Compares findings from different sources |
| RAG Analytics | Shows numbers and charts about the search results |
| Evaluation Center | Shows basic scores and citations for an answer |
| Advanced RAG Quality Monitor | Calculates precision, recall and F1 |
| System Health | Shows whether the system parts are working |

## How it works

1. You ask a question.
2. The app searches PubMed.
3. The articles are cleaned and cut into small pieces.
4. Each piece is turned into numbers (embeddings) and saved in ChromaDB.
5. The pieces closest to your question are picked.
6. A language model (Groq) writes the answer using those pieces. Ollama is a local backup.

This method is called RAG (Retrieval-Augmented Generation).

## Technologies used

| Area | Technology |
|---|---|
| Programming language | Python |
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| Method | RAG (Retrieval-Augmented Generation) |
| Language model (LLM) | Groq, with Ollama as a local backup |
| Embedding model | all-MiniLM-L6-v2 (ONNX Runtime) |
| Vector database | ChromaDB |
| Research source | PubMed |
| Text splitting | LangChain text splitters |
| PDF reading | pypdf |
| Data handling | NumPy, pandas |
| Charts | Plotly |
| Version control | Git, GitHub |
| Deployment | Streamlit Community Cloud, Render |

## Folder structure

```text
GeneralMedicoAI/
├── Backend/
│   ├── engine.py             Main logic: search, embeddings, answers
│   ├── main.py               FastAPI server
│   └── requirements.txt      Backend packages
├── Frontend/
│   ├── .streamlit/
│   │   └── config.toml       Colours for local and Render
│   ├── app.py                The screens of the app
│   ├── api_client.py         Connects the screens to the backend
│   ├── ui_theme.py           Design (black and white)
│   └── requirements.txt      Frontend packages
├── Cloud/
│   ├── streamlit_app.py      Start file for Streamlit Cloud
│   └── requirements.txt      Cloud packages
├── .streamlit/
│   └── config.toml           Colours for Streamlit Cloud
├── .env.example              Example settings file
├── .gitignore                Files that must not go to GitHub
├── requirements.txt          Project package list
└── README.md                 This file
```

## Run on your computer

### 1. Get the project

```powershell
git clone https://github.com/Kumarprrr/GeneralMedicoAI.git
cd GeneralMedicoAI
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install the packages

```powershell
pip install -r Backend\requirements.txt
pip install -r Frontend\requirements.txt
```

### 4. Add your keys

Create a file named `.env` in the main project folder:

```text
GROQ_API_KEY=your-groq-key
BACKEND_API_KEY=any-long-secret-text
BACKEND_URL=http://127.0.0.1:8000
```

Never upload `.env` to GitHub.

### 5. Start the backend (terminal 1)

```powershell
cd Backend
python -m uvicorn main:app --port 8000
```

### 6. Start the frontend (terminal 2)

```powershell
cd Frontend
python -m streamlit run app.py
```

Open the address shown in the terminal, usually `http://localhost:8501`.

The first question is slower because the embedding model is downloaded.

## Backend addresses (API)

| Method | Path | Use |
|---|---|---|
| GET | `/health` | Check that the server is running |
| GET | `/status` | System status |
| GET | `/docs` | API test page |
| POST | `/ask` | Ask a medical question |
| POST | `/research/search` | Search PubMed |
| POST | `/research/index` | Save articles |
| POST | `/compare` | Compare evidence |
| GET | `/pdfs` | List PDFs |
| POST | `/pdfs` | Upload a PDF |
| POST | `/pdfs/ask` | Ask about PDFs |
| DELETE | `/pdfs/{id}` | Delete a PDF |
| POST | `/evaluate` | Basic answer check |
| POST | `/evaluate/advanced` | Precision, recall and F1 |

## Put it online

### Option 1: Streamlit Community Cloud (free)

This runs the screens and `engine.py` together. It does not use the FastAPI server.

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Create an app from this repository, branch `main`.
3. Main file path: `Cloud/streamlit_app.py`
4. Python version: 3.12
5. Under **Secrets**, add:

```toml
GROQ_API_KEY = "your-groq-key"
```

### Option 2: Render (two services)

| Setting | Backend | Frontend |
|---|---|---|
| Root Directory | `Backend` | `Frontend` |
| Build Command | `pip install -r requirements.txt` | `pip install -r requirements.txt` |
| Start Command | `uvicorn main:app --host 0.0.0.0 --port $PORT` | `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT` |
| Settings | `GROQ_API_KEY`, `BACKEND_API_KEY` | `BACKEND_API_KEY`, `BACKEND_URL` |

`BACKEND_API_KEY` must be the same in both. `BACKEND_URL` is the backend's Render address.

The Render free plan is slow and has little memory.

## Limits

- Answers are based mainly on short paper summaries (abstracts), not full papers.
- The model can give wrong statements or wrong PMIDs.
- Saved PDFs and data can be lost when a free cloud app restarts.
- There is no user login in the app.
- Do not upload patient or personal documents.