"""GeneralMedicoAI FastAPI backend."""

import json
import os
import secrets
from io import BytesIO
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

import engine

# Set BACKEND_API_KEY in .env (required before deploying online)
API_KEY = os.getenv("BACKEND_API_KEY", "").strip()


def check_key(x_api_key: str = Header(default="")):
    # Render sets RENDER=true: never run open on the internet
    if not API_KEY and os.getenv("RENDER"):
        raise HTTPException(503, "BACKEND_API_KEY is not set.")
    if API_KEY and not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "Invalid API key.")


def to_json(value):
    """Turn engine results (numpy, paths, tables) into plain JSON."""
    def convert(item):
        if isinstance(item, pd.DataFrame):
            return json.loads(item.to_json(orient="records"))
        if hasattr(item, "item"):
            return item.item()
        return str(item)
    return json.loads(json.dumps(value, default=convert))


class Question(BaseModel):
    question: str
    top_k: int = 8
    max_articles: int = 60


class Search(BaseModel):
    query: str
    limit: int = 30


class Articles(BaseModel):
    articles: list[dict]


class PdfQuestion(BaseModel):
    question: str
    document_ids: Optional[list[str]] = None
    top_k: int = 8


class Comparison(BaseModel):
    question: str
    document_ids: Optional[list[str]] = None
    top_k: int = 8
    include_pubmed: bool = True


class Evaluation(BaseModel):
    result: dict
    relevant_source_ids: Optional[list[str]] = None
    run_model_evaluation: bool = False


app = FastAPI(title="GeneralMedicoAI API")
api = APIRouter(dependencies=[Depends(check_key)])


@app.get("/health")
def health():
    return {"status": "ok"}


@api.post("/ask")
def ask(body: Question):
    result = engine.ask_generalmedicoai(
        question=body.question, top_k=body.top_k, max_articles=body.max_articles
    )
    result.pop("ingestion", None)
    return to_json(result)


@api.post("/research/search")
def research_search(body: Search):
    query = engine.generate_pubmed_query(body.query)
    pmids = engine.search_pubmed(query, body.limit)
    articles = engine.clean_articles(engine.fetch_pubmed_articles(pmids))
    return to_json({"articles": articles})


@api.post("/research/index")
def research_index(body: Articles):
    table = pd.DataFrame(body.articles)
    chunks = engine.chunk_articles(engine.prepare_article_text(table))
    return to_json({"indexed": engine.index_chunks(chunks)})


@api.get("/pdfs")
def pdf_list():
    return to_json(engine.list_medical_pdfs())


@api.post("/pdfs")
def pdf_upload(file: UploadFile = File(...)):
    data = BytesIO(file.file.read())
    return to_json(engine.ingest_medical_pdf(data, filename=file.filename))


@api.delete("/pdfs/{document_id}")
def pdf_delete(document_id: str):
    return to_json(engine.delete_medical_pdf(document_id))


@api.post("/pdfs/ask")
def pdf_ask(body: PdfQuestion):
    return to_json(engine.ask_medical_pdfs(
        body.question, top_k=body.top_k, document_ids=body.document_ids
    ))


@api.post("/compare")
def compare(body: Comparison):
    return to_json(engine.compare_research_sources(
        question=body.question,
        document_ids=body.document_ids,
        top_k=body.top_k,
        allowed_pmids=None if body.include_pubmed else [],
    ))


@api.post("/evaluate")
def evaluate(body: Evaluation):
    return to_json(engine.evaluate_rag_result(body.result))


@api.post("/evaluate/advanced")
def evaluate_advanced(body: Evaluation):
    return to_json(engine.evaluate_rag_advanced(
        result=body.result,
        relevant_source_ids=body.relevant_source_ids,
        run_model_evaluation=body.run_model_evaluation,
    ))


@api.get("/status")
def status():
    return to_json({
        **engine.get_extended_system_status(),
        "pubmed_chunks": engine.get_chroma_collection().count(),
        "pdf_chunks": engine.get_pdf_collection().count(),
    })


app.include_router(api)