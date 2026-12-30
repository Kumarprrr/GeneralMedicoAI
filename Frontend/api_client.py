"""Calls the FastAPI backend, using the same names as engine.py."""
import json
import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
KEY = os.getenv("BACKEND_API_KEY", "").strip()
PDF_COLLECTION_NAME = "medical_pdf_research"

def call(method, path, **kwargs):
    r = requests.request(method, URL + path, headers={"X-API-Key": KEY}, timeout=600, **kwargs)
    if not r.ok:
        raise RuntimeError(f"Backend error {r.status_code}: {r.text[:300]}")
    return r.json()

def get_pubmed_url(pmid):
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

def ask_generalmedicoai(question, top_k=8, max_articles=60, **_):
    return call("POST", "/ask", json={"question": question, "top_k": top_k, "max_articles": max_articles})

def evaluate_rag_result(result):
    return call("POST", "/evaluate", json={"result": result})

def evaluate_rag_advanced(result, relevant_source_ids=None, run_model_evaluation=False):
    return call("POST", "/evaluate/advanced", json={"result": result,
        "relevant_source_ids": relevant_source_ids, "run_model_evaluation": run_model_evaluation})

# The backend searches in one request, so these steps just pass values on
def generate_pubmed_query(question):
    return question

def search_pubmed(query, limit=30):
    return (query, limit)

def fetch_pubmed_articles(search):
    return search

def clean_articles(search):
    data = call("POST", "/research/search", json={"query": search[0], "limit": search[1]})
    return pd.DataFrame(data["articles"], columns=["pmid", "title", "abstract", "journal", "publication_year"])

def prepare_article_text(table):
    return table

def chunk_articles(table):
    return table

def index_chunks(table):
    rows = json.loads(table.to_json(orient="records"))
    return call("POST", "/research/index", json={"articles": rows})["indexed"]

def list_medical_pdfs():
    return call("GET", "/pdfs")

def ingest_medical_pdf(pdf_file, filename=None):
    return call("POST", "/pdfs", files={"file": (filename, pdf_file.getvalue(), "application/pdf")})

def delete_medical_pdf(document_id):
    return call("DELETE", f"/pdfs/{document_id}")

def ask_medical_pdfs(question, top_k=8, document_ids=None):
    return call("POST", "/pdfs/ask", json={"question": question, "top_k": top_k, "document_ids": document_ids})

def compare_research_sources(question, document_ids=None, top_k=8, allowed_pmids=None):
    return call("POST", "/compare", json={"question": question, "document_ids": document_ids,
        "top_k": top_k, "include_pubmed": allowed_pmids is None})

def get_extended_system_status():
    return call("GET", "/status")

class _Collection:
    def __init__(self, key):
        self.key = key

    def count(self):
        return get_extended_system_status()[self.key]

def get_chroma_collection():
    return _Collection("pubmed_chunks")

def get_pdf_collection():
    return _Collection("pdf_chunks")
