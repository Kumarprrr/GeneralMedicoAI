"""
GeneralMedicoAI - Complete RAG Engine

Modules:
1. PubMed Medical Research RAG
2. Medical PDF Intelligence
3. Clinical Evidence Comparison
4. Advanced RAG Evaluation
5. System Health

Architecture:

PubMed:
Question -> PubMed -> Cleaning -> Chunking -> Embeddings
-> ChromaDB -> Retrieval -> Groq/Ollama -> Answer

Medical PDFs:
PDF -> Text Extraction -> Page-aware Chunking -> Embeddings
-> Separate ChromaDB Collection -> Retrieval -> Answer

Evidence Comparison:
PubMed + PDFs -> Combined Evidence -> Comparison

Evaluation:
Retrieval Metrics + Citation Integrity + Model-based Review
"""

import os
import re
import json
import hashlib
import xml.etree.ElementTree as ET

from io import BytesIO
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone

import requests
import numpy as np
import pandas as pd
import chromadb

from dotenv import load_dotenv
from pypdf import PdfReader

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


class SentenceTransformer:
    """Same MiniLM model, run with ONNX instead of PyTorch to save memory."""

    def __init__(self, *args, **kwargs):
        self._model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        rows = []
        for i in range(0, len(items), 8):  # small batches use less memory
            rows.extend(self._model(items[i:i + 8]))
        vectors = np.array(rows, dtype="float32")
        return vectors[0] if single else vectors

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma_db"

for folder in (RAW_DIR, PROCESSED_DIR, CHROMA_DIR):
    folder.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_DIR / ".env", override=False)


# ============================================================
# 2. API AND MODEL CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
).strip()

GROQ_URL = (
    "https://api.groq.com/openai/v1/chat/completions"
)

OLLAMA_URL = (
    os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    ).rstrip("/")
    + "/api/generate"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
).strip()

ENABLE_OLLAMA_FALLBACK = True

PUBMED_BASE = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
)

PUBMED_EMAIL = os.getenv(
    "PUBMED_EMAIL",
    ""
).strip()

PUBMED_API_KEY = os.getenv(
    "NCBI_API_KEY",
    ""
).strip()

REQUEST_TIMEOUT = (10, 60)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 60

DEFAULT_MAX_ARTICLES = 60
DEFAULT_TOP_K = 8

MIN_COSINE_SIMILARITY = 0.25

ARTICLE_COLUMNS = [
    "pmid",
    "title",
    "abstract",
    "journal",
    "publication_year"
]

LAST_PROVIDER_USED = "Not called"


# ============================================================
# 3. PDF CONFIGURATION
# ============================================================

PDF_COLLECTION_NAME = "medical_pdf_research"

PDF_MAX_SIZE_MB = 25
PDF_MAX_PAGES = 500

PDF_CHUNK_SIZE = 700
PDF_CHUNK_OVERLAP = 100

DEFAULT_PDF_TOP_K = 8


# ============================================================
# 4. EMBEDDING MODEL AND CHROMADB
# ============================================================

@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the embedding model once."""

    return SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )


@lru_cache(maxsize=1)
def get_chroma_client():
    """Create a persistent ChromaDB client."""

    return chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )


@lru_cache(maxsize=1)
def get_chroma_collection():
    """
    Existing PubMed collection.

    This collection is preserved.
    """

    client = get_chroma_client()

    return client.get_or_create_collection(
        name="pubmed_research",
        metadata={"hnsw:space": "cosine"}
    )


@lru_cache(maxsize=1)
def get_pdf_collection():
    """
    Dedicated collection for uploaded medical PDFs.

    PDF documents never mix with PubMed records.
    """

    client = get_chroma_client()

    return client.get_or_create_collection(
        name=PDF_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


def get_system_status():
    """Return basic engine and PubMed database information."""

    try:
        collection = get_chroma_collection()

        database_count = collection.count()

        database_status = "Connected"

    except Exception as exc:

        database_count = 0

        database_status = (
            f"Unavailable: {str(exc)[:150]}"
        )

    return {
        "project_directory": str(PROJECT_DIR),
        "database_status": database_status,
        "indexed_chunks": database_count,
        "groq_configured": bool(GROQ_API_KEY),
        "groq_model": GROQ_MODEL,
        "ollama_model": OLLAMA_MODEL,
        "embedding_model": EMBEDDING_MODEL_NAME
    }


# ============================================================
# 5. LLM PROVIDER ROUTING
# ============================================================

def call_ollama(
    prompt,
    temperature=0.2,
    max_tokens=900
):
    """Generate a response using local Ollama."""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": min(
                max(64, int(max_tokens)),
                1200
            )
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=(10, 300)
    )

    response.raise_for_status()

    answer = str(
        response.json().get("response", "")
    ).strip()

    if not answer:
        raise RuntimeError(
            "Ollama returned an empty response."
        )

    return answer


def call_llm(
    prompt,
    temperature=0.2,
    max_tokens=1200
):
    """
    Primary: Groq
    Fallback: Ollama
    """

    global LAST_PROVIDER_USED

    cloud_error = None

    if GROQ_API_KEY:

        try:

            response = requests.post(
                GROQ_URL,
                headers={
                    "Authorization": (
                        f"Bearer {GROQ_API_KEY}"
                    ),
                    "Content-Type": "application/json"
                },
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are GeneralMedicoAI, a careful "
                                "medical research information assistant. "
                                "Use supplied evidence faithfully. "
                                "State uncertainty. Distinguish association "
                                "from causation. Never invent sources "
                                "or findings. Do not diagnose or prescribe."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": temperature,
                    "max_tokens": int(max_tokens),
                    **(
                        {"reasoning_effort": "low"}
                        if "gpt-oss" in GROQ_MODEL
                        else {}
                    )
                },
                timeout=(15, 180)
            )

            response.raise_for_status()

            data = response.json()

            if data["choices"][0].get("finish_reason") == "length":
                print("Warning: Groq answer hit the length limit.")

            answer = str(
                data["choices"][0]["message"].get(
                    "content"
                ) or ""
            ).strip()

            if not answer:
                raise RuntimeError(
                    "Groq returned an empty answer."
                )

            # Tidy formatting that the app cannot display
            answer = re.sub(r"<br\s*/?>", " ", answer)
            answer = answer.replace("\u3010", "(").replace("\u3011", ")")

            LAST_PROVIDER_USED = (
                f"Groq ({GROQ_MODEL})"
            )

            return answer

        except Exception as exc:

            cloud_error = exc

    else:

        cloud_error = RuntimeError(
            "GROQ_API_KEY is not configured."
        )

    if ENABLE_OLLAMA_FALLBACK:

        try:

            answer = call_ollama(
                prompt,
                temperature,
                max_tokens
            )

            LAST_PROVIDER_USED = (
                f"Ollama ({OLLAMA_MODEL})"
            )

            return answer

        except Exception as local_error:

            LAST_PROVIDER_USED = "Unavailable"

            raise RuntimeError(
                "Both LLM providers are unavailable. "
                f"Groq: {cloud_error}; "
                f"Ollama: {local_error}"
            ) from local_error

    LAST_PROVIDER_USED = "Unavailable"

    raise RuntimeError(
        "Groq is unavailable and local fallback is disabled: "
        f"{cloud_error}"
    )


# ============================================================
# 6. DYNAMIC PUBMED QUERY GENERATION
# ============================================================

def generate_pubmed_query(
    question,
    use_llm=False
):
    question = str(question or "").strip()

    if not question:
        raise ValueError(
            "Please enter a medical research question."
        )

    if use_llm:

        prompt = f"""
Convert this medical research question into a concise
PubMed search query.

Preserve the disease/topic and the intent.

Return only the query.

Question: {question}
"""

        try:

            candidate = call_llm(
                prompt,
                temperature=0.0,
                max_tokens=180
            )

            candidate = (
                candidate.strip().strip("\"'`")
            )

            if (
                candidate
                and len(candidate) <= 500
                and not candidate.lower().startswith(
                    ("answer:", "the answer")
                )
            ):
                return candidate

        except Exception:
            pass

    text = re.sub(
        r"\s+",
        " ",
        question.lower()
    ).strip()

    intent_patterns = [
        r"risk factors?",
        r"symptoms?",
        r"complications?",
        r"causes?",
        r"treatments?",
        r"management",
        r"prevention",
        r"diagnosis",
        r"prognosis",
        r"side effects?",
        r"effects?",
        r"associated factors",
        r"mechanisms?"
    ]

    intents = []

    for pattern in intent_patterns:

        match = re.search(
            rf"\b(?:{pattern})\b",
            text
        )

        if match:

            intents.append(
                match.group(0)
            )

            text = (
                text[:match.start()]
                + " "
                + text[match.end():]
            )

    stop_words = {
        "what", "are", "the", "for", "how",
        "does", "do", "is", "of", "and",
        "in", "on", "with", "a", "an", "to",
        "can", "available", "major", "early",
        "common", "commonly", "affect",
        "affects", "affected", "impact",
        "impacting", "please", "explain",
        "describe", "discuss",
        "tell", "me", "about", "i", "my", "you",
        "why", "when", "which", "who", "should",
        "get", "got", "have", "has", "am", "be",
        "give", "there", "it", "this", "that",
        "best", "some", "any", "up", "of",
        "associated", "association", "between"
    }

    known_topic_phrases = [
        "chronic kidney disease",
        "type 2 diabetes",
        "type 1 diabetes",
        "cardiovascular disease",
        "heart failure",
        "heart disease",
        "coronary artery disease",
        "chronic obstructive pulmonary disease"
    ]

    topic_clauses = []

    for phrase in known_topic_phrases:

        if phrase in text:

            topic_clauses.append(
                f'"{phrase}"[Title/Abstract]'
            )

            text = text.replace(
                phrase,
                " "
            )

            break

    topic_terms = [
        term
        for term in re.findall(
            r"[a-z0-9]+",
            text
        )
        if term not in stop_words
    ]

    if not topic_clauses:

        topic_clauses.extend(
            f'"{term}"[Title/Abstract]'
            for term in topic_terms[:8]
        )

    if not topic_clauses:

        topic_terms = [
            term
            for term in re.findall(
                r"[a-z0-9]+",
                question.lower()
            )
            if term not in stop_words
        ]

        topic_clauses.extend(
            f'"{term}"[Title/Abstract]'
            for term in topic_terms[:8]
        )

    if not topic_clauses:

        raise ValueError(
            "The question did not contain searchable medical terms."
        )

    clauses = [
        f'"{intent}"[Title/Abstract]'
        for intent in dict.fromkeys(intents)
    ]

    clauses.extend(topic_clauses)

    return " AND ".join(clauses)


# ============================================================
# 7. PUBMED SEARCH AND ARTICLE FETCHING
# ============================================================

def _pubmed_params(params):
    params = dict(params)

    if PUBMED_EMAIL:
        params["email"] = PUBMED_EMAIL

    if PUBMED_API_KEY:
        params["api_key"] = PUBMED_API_KEY

    return params


def search_pubmed(
    search_query,
    max_results=DEFAULT_MAX_ARTICLES
):
    if not str(search_query).strip():

        raise ValueError(
            "PubMed search query cannot be empty."
        )

    params = _pubmed_params({
        "db": "pubmed",
        "term": search_query,
        "retmax": max(
            1,
            min(int(max_results), 500)
        ),
        "retmode": "json",
        "sort": "relevance"
    })

    response = requests.get(
        f"{PUBMED_BASE}/esearch.fcgi",
        params=params,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    if "esearchresult" not in data:

        raise RuntimeError(
            "Unexpected PubMed search response."
        )

    return list(
        dict.fromkeys(
            data["esearchresult"].get(
                "idlist",
                []
            )
        )
    )


def fetch_pubmed_articles(
    article_ids,
    batch_size=100
):
    articles = []

    ids = list(
        dict.fromkeys(
            str(value)
            for value in article_ids
            if str(value).strip()
        )
    )

    batch_size = max(
        1,
        int(batch_size)
    )

    for start in range(
        0,
        len(ids),
        batch_size
    ):

        batch = ids[
            start:start + batch_size
        ]

        params = _pubmed_params({
            "db": "pubmed",
            "id": ",".join(batch),
            "retmode": "xml"
        })

        response = requests.get(
            f"{PUBMED_BASE}/efetch.fcgi",
            params=params,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        root = ET.fromstring(
            response.content
        )

        for item in root.findall(
            ".//PubmedArticle"
        ):

            title_node = item.find(
                ".//ArticleTitle"
            )

            title = (
                "".join(
                    title_node.itertext()
                ).strip()
                if title_node is not None
                else ""
            )

            abstract_sections = []

            for section in item.findall(
                ".//Abstract/AbstractText"
            ):

                label = (
                    section.attrib.get("Label")
                    or section.attrib.get("NlmCategory")
                )

                section_text = " ".join(
                    "".join(
                        section.itertext()
                    ).split()
                )

                if section_text:

                    abstract_sections.append(
                        (
                            f"{label}: {section_text}"
                            if label
                            else section_text
                        )
                    )

            year = item.findtext(
                ".//PubDate/Year",
                default=""
            )

            if not year:

                medline_date = item.findtext(
                    ".//PubDate/MedlineDate",
                    default=""
                )

                year_match = re.search(
                    r"\b(19|20)\d{2}\b",
                    medline_date
                )

                year = (
                    year_match.group(0)
                    if year_match
                    else ""
                )

            articles.append({
                "pmid": item.findtext(
                    ".//PMID",
                    default=""
                ).strip(),
                "title": title,
                "abstract": " ".join(
                    abstract_sections
                ),
                "journal": item.findtext(
                    ".//Journal/Title",
                    default=""
                ).strip(),
                "publication_year": year
            })

    return articles


# ============================================================
# 8. CLEAN AND PREPARE ARTICLES
# ============================================================

def clean_articles(articles):

    if not articles:

        return pd.DataFrame(
            columns=ARTICLE_COLUMNS
        )

    frame = pd.DataFrame(articles)

    for column in ARTICLE_COLUMNS:

        if column not in frame:
            frame[column] = ""

    for column in ARTICLE_COLUMNS:

        frame[column] = (
            frame[column]
            .fillna("")
            .astype(str)
            .str.replace(
                r"\s+",
                " ",
                regex=True
            )
            .str.strip()
        )

    frame = frame[
        (frame["pmid"] != "")
        & (frame["title"] != "")
        & (frame["abstract"] != "")
    ]

    frame = frame.drop_duplicates(
        subset="pmid",
        keep="first"
    ).reset_index(drop=True)

    return frame[ARTICLE_COLUMNS]


def prepare_article_text(cleaned):

    prepared = cleaned.copy()

    if prepared.empty:

        prepared["article_text"] = pd.Series(
            dtype=str
        )

    else:

        prepared["article_text"] = (
            "Title: "
            + prepared["title"]
            + "\nAbstract: "
            + prepared["abstract"]
        )

    return prepared


# ============================================================
# 9. PUBMED CHUNKING AND STABLE IDS
# ============================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


def chunk_articles(prepared):

    rows = []

    for row in prepared.to_dict("records"):

        for index, chunk in enumerate(
            text_splitter.split_text(
                row["article_text"]
            )
        ):

            if chunk.strip():

                rows.append({
                    "pmid": row["pmid"],
                    "title": row["title"],
                    "journal": row["journal"],
                    "publication_year": row[
                        "publication_year"
                    ],
                    "chunk_index": index,
                    "chunk_text": chunk
                })

    return pd.DataFrame(
        rows,
        columns=[
            "pmid",
            "title",
            "journal",
            "publication_year",
            "chunk_index",
            "chunk_text"
        ]
    )


def stable_chunk_id(row):

    digest = hashlib.sha256(
        (
            f"{row['pmid']}|"
            f"{row['chunk_index']}|"
            f"{row['chunk_text']}"
        ).encode("utf-8")
    ).hexdigest()[:20]

    return (
        f"pubmed-{row['pmid']}-"
        f"{row['chunk_index']}-{digest}"
    )


# ============================================================
# 10. PUBMED EMBEDDINGS AND INDEXING
# ============================================================

def index_chunks(
    chunks_df,
    batch_size=128
):

    if chunks_df.empty:
        return 0

    embedding_model = get_embedding_model()

    collection = get_chroma_collection()

    total = 0

    records = chunks_df.to_dict(
        "records"
    )

    batch_size = max(
        1,
        int(batch_size)
    )

    for start in range(
        0,
        len(records),
        batch_size
    ):

        batch = records[
            start:start + batch_size
        ]

        texts = [
            row["chunk_text"]
            for row in batch
        ]

        vectors = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False
        ).astype("float32")

        collection.upsert(
            ids=[
                stable_chunk_id(row)
                for row in batch
            ],
            documents=texts,
            embeddings=vectors.tolist(),
            metadatas=[
                {
                    "pmid": str(row["pmid"]),
                    "title": str(row["title"]),
                    "journal": str(row["journal"]),
                    "publication_year": str(
                        row["publication_year"]
                    ),
                    "chunk_index": int(
                        row["chunk_index"]
                    )
                }
                for row in batch
            ]
        )

        total += len(batch)

    return total


# ============================================================
# 11. DYNAMIC PUBMED QUESTION INGESTION
# ============================================================

def ingest_for_question(
    question,
    max_articles=DEFAULT_MAX_ARTICLES,
    use_llm_query=False
):

    search_query = generate_pubmed_query(
        question,
        use_llm=use_llm_query
    )

    pmids = search_pubmed(
        search_query,
        max_results=max_articles
    )

    if not pmids:

        # Retry: search all words together without field limits
        broad_query = " ".join(
            re.findall(r'"([^"]+)"', search_query)
        )

        if broad_query:

            search_query = broad_query

            pmids = search_pubmed(
                search_query,
                max_results=max_articles
            )

    if not pmids:

        return {
            "search_query": search_query,
            "articles": pd.DataFrame(
                columns=ARTICLE_COLUMNS
            ),
            "chunks": pd.DataFrame(),
            "indexed_chunks": 0,
            "pmid_count": 0
        }

    fetched = fetch_pubmed_articles(
        pmids
    )

    cleaned = clean_articles(
        fetched
    )

    prepared = prepare_article_text(
        cleaned
    )

    chunks = chunk_articles(
        prepared
    )

    indexed = (
        index_chunks(chunks)
        if not chunks.empty
        else 0
    )

    question_hash = hashlib.sha256(
        " ".join(
            question.lower().split()
        ).encode()
    ).hexdigest()[:12]

    cleaned.to_csv(
        PROCESSED_DIR
        / f"pubmed_articles_{question_hash}.csv",
        index=False
    )

    if not chunks.empty:

        chunks.to_csv(
            PROCESSED_DIR
            / f"pubmed_chunks_{question_hash}.csv",
            index=False
        )

    return {
        "search_query": search_query,
        "articles": cleaned,
        "chunks": chunks,
        "indexed_chunks": indexed,
        "pmid_count": len(pmids)
    }


# ============================================================
# 12. PUBMED SEMANTIC EVIDENCE RETRIEVAL
# ============================================================

def retrieve_evidence(
    question,
    top_k=DEFAULT_TOP_K,
    candidate_k=30,
    min_similarity=MIN_COSINE_SIMILARITY,
    max_chunks_per_article=2,
    allowed_pmids=None
):

    collection = get_chroma_collection()

    count = collection.count()

    if count == 0:
        return []

    embedding_model = get_embedding_model()

    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    query_args = {
        "query_embeddings": query_vector.tolist(),
        "n_results": min(
            max(1, int(candidate_k)),
            count
        ),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if allowed_pmids is not None:

        allowed_pmids = [
            str(pmid)
            for pmid in allowed_pmids
            if str(pmid).strip()
        ]

        if not allowed_pmids:
            return []

        query_args["where"] = {
            "pmid": {
                "$in": allowed_pmids
            }
        }

    result = collection.query(
        **query_args
    )

    docs = result.get(
        "documents",
        [[]]
    )[0]

    metas = result.get(
        "metadatas",
        [[]]
    )[0]

    distances = result.get(
        "distances",
        [[]]
    )[0]

    evidence = []

    per_article = {}

    for doc, meta, distance in zip(
        docs,
        metas,
        distances
    ):

        meta = meta or {}

        similarity = 1.0 - float(
            distance
        )

        pmid = str(
            meta.get("pmid", "")
        )

        if (
            not doc
            or not pmid
            or similarity < float(min_similarity)
        ):
            continue

        # A title alone is not evidence: skip title-only passages
        if str(doc).startswith("Title:") and "Abstract:" not in str(doc):
            continue

        if (
            per_article.get(pmid, 0)
            >= max_chunks_per_article
        ):
            continue

        per_article[pmid] = (
            per_article.get(pmid, 0) + 1
        )

        evidence.append({
            "pmid": pmid,
            "title": str(
                meta.get("title", "")
            ),
            "journal": str(
                meta.get("journal", "")
            ),
            "publication_year": str(
                meta.get("publication_year", "")
            ),
            "text": str(doc),
            "similarity": similarity
        })

        if len(evidence) >= max(
            1,
            int(top_k)
        ):
            break

    return evidence


def format_evidence(
    evidence,
    max_context_chars=7500
):

    blocks = []

    used = 0

    for item in evidence:

        block = (
            f"[PMID: {item['pmid']}] "
            f"{item['title']} "
            f"({item['journal']}, "
            f"{item['publication_year']})\n"
            f"{item['text']}"
        )

        if used + len(block) > max_context_chars:
            continue

        blocks.append(block)

        used += len(block)

    return "\n\n".join(blocks)


# ============================================================
# 13. PUBMED EVIDENCE-CONSTRAINED PROMPT
# ============================================================

def build_rag_prompt(
    question,
    evidence,
    max_context_chars=7500
):

    context = format_evidence(
        evidence,
        max_context_chars=max_context_chars
    )

    allowed_pmids = sorted({
        str(item["pmid"])
        for item in evidence
        if item.get("pmid")
    })

    if not context:

        raise ValueError(
            "No sufficiently relevant evidence "
            "is available to build a grounded answer."
        )

    return f"""
You are GeneralMedicoAI, a careful medical research
information assistant.

USER QUESTION:
{question}

RETRIEVED PUBMED ABSTRACT EVIDENCE:
{context}

ALLOWED PMIDs:
{", ".join(allowed_pmids)}

STRICT MEDICAL EVIDENCE RULES:

1. Answer the exact question using the retrieved evidence.

2. Do not introduce medical findings, statistics,
   symptoms, treatments or clinical recommendations
   that are not supported by the retrieved evidence.

3. Every important research claim must have an
   immediately relevant citation in this format:
   (PMID: number).

4. A PMID may only support claims that are actually
   present in its retrieved evidence.

5. Use only the allowed PMIDs provided above.
   Never invent or modify a PMID.

6. Do not invent percentages, prevalence values,
   frequencies, study sizes or statistical results.

7. If a study describes a symptom as common but
   provides no percentage, use qualitative wording.
   Do not manufacture numerical estimates.

8. Clearly distinguish association from causation.

9. When research findings conflict, explain the
   disagreement without selecting an unsupported
   conclusion.

10. Explain medical terminology in simple language.

11. Distinguish common symptoms, less common symptoms
    and warning signs when the evidence supports
    these categories.

12. Do not diagnose an individual, prescribe
    medication or provide medication dosages.

13. For potentially serious symptoms, recommend
    appropriate professional medical assessment.
    For severe or life-threatening symptoms, advise
    emergency medical care.

14. If the retrieved evidence is insufficient,
    explicitly acknowledge the limitation instead
    of guessing.

ANSWER PRESENTATION:

- Start with a direct answer.
- Use meaningful headings.
- Use short headings and bullet lists, not tables.
- Never use HTML tags such as <br>.
- Write citations in round brackets: (PMID: number).
- Keep the whole answer under 450 words.
- SAFETY EXCEPTION to the evidence rules: if the question involves
  a condition that can become urgent, START the answer with a
  section titled "Urgent warning signs (general medical guidance,
  not from the retrieved papers)". Include only well-established
  warning signs and when to get emergency help. No PMIDs, no
  medicine doses. Do not repeat this section later.
- Cite a PMID for an item only if that PMID's passage names it.
- Do not say "most frequent" or rank items unless a passage
  gives that comparison. Say "commonly reported" instead.
- Do not create categories the evidence does not support.
- End with a short "Limits of this answer" note before the
  evidence list: the list may be incomplete, findings can vary
  between patient groups, and only abstract excerpts were read.
- For symptom questions, do not describe a symptom as harmless.
  Any coughing up of blood needs prompt medical assessment.
- Do not present symptoms from studies of treatment (chemotherapy or surgery) as signs of the disease.
- Avoid repeating the same information.
- Keep explanations concise and understandable.
- Attach citations to the relevant claims.
- End with an "Evidence used" section listing only
  sources actually cited in the answer.

Write a clear, professional, medically cautious
research response.
""".strip() + no_repeat_rule(question)


def no_repeat_rule(question):
    """Stop the model repeating a safety note the code already adds."""

    text = str(question or "").lower()

    for keywords in SAFETY_NOTES:

        if any(word in text for word in keywords):

            return (
                "\n\nFINAL RULE: a safety warning is already shown "
                "above your answer. Do NOT write any urgent-warning, "
                "emergency or when-to-seek-care section."
            )

    return ""


def remove_unknown_citations(answer, evidence):
    """Flag any PMID that was not in the retrieved evidence."""

    allowed = {str(item["pmid"]) for item in evidence}

    # Tidy formatting that the app cannot display
    answer = re.sub(r"<br\s*/?>", " ", answer)
    answer = answer.replace("【", "(").replace("】", ")")

    def check(match):

        if match.group(1) in allowed:
            return match.group(0)

        return "unverified citation removed"

    return re.sub(
        r"PMID\s*:?\s*(\d+)",
        check,
        answer
    )


# ============================================================
# 14. MAIN GENERALMEDICOAI FUNCTION
# ============================================================

def _ask_research(
    question,
    top_k=DEFAULT_TOP_K,
    max_articles=DEFAULT_MAX_ARTICLES,
    auto_ingest=True,
    use_llm_query=False,
    min_similarity=MIN_COSINE_SIMILARITY
):

    question = str(
        question or ""
    ).strip()

    if len(question) < 5:

        return {
            "question": question,
            "answer": (
                "Please enter a complete medical research question."
            ),
            "sources": [],
            "retrieved": [],
            "status": "invalid_question"
        }

    ingestion = None

    try:

        if auto_ingest:

            ingestion = ingest_for_question(
                question,
                max_articles,
                use_llm_query
            )

    except Exception as exc:

        return {
            "question": question,
            "answer": (
                f"PubMed research retrieval failed: {exc}. "
                "No evidence-based answer was generated."
            ),
            "sources": [],
            "retrieved": [],
            "status": "pubmed_error"
        }

    allowed_pmids = None

    if auto_ingest:

        current_articles = (
            ingestion or {}
        ).get("articles")

        allowed_pmids = (
            current_articles["pmid"]
            .astype(str)
            .tolist()
            if (
                current_articles is not None
                and not current_articles.empty
            )
            else []
        )

    try:

        evidence = retrieve_evidence(
            question,
            top_k=top_k,
            min_similarity=min_similarity,
            allowed_pmids=allowed_pmids
        )

    except Exception as exc:

        return {
            "question": question,
            "answer": (
                f"Evidence retrieval failed: {exc}"
            ),
            "sources": [],
            "retrieved": [],
            "ingestion": ingestion,
            "status": "retrieval_error"
        }

    if not evidence:

        return {
            "question": question,
            "answer": (
                "I could not find sufficiently relevant indexed "
                "PubMed abstract evidence to answer this question "
                "reliably. Try refining the question or broadening "
                "the research search. This system will not fill "
                "the evidence gap with an invented answer."
            ),
            "sources": [],
            "retrieved": [],
            "ingestion": ingestion,
            "status": "insufficient_evidence"
        }

    prompt = build_rag_prompt(
        question,
        evidence
    )

    try:

        answer = call_llm(
            prompt,
            temperature=0.2,
            max_tokens=3000
        )

        answer = remove_unknown_citations(
            answer,
            evidence
        )

        return {
            "question": question,
            "answer": answer,
            "sources": evidence,
            "retrieved": evidence,
            "ingestion": ingestion,
            "provider": LAST_PROVIDER_USED,
            "status": "success"
        }

    except Exception as exc:

        return {
            "question": question,
            "answer": (
                f"Answer generation is unavailable: {exc}"
            ),
            "sources": evidence,
            "retrieved": evidence,
            "ingestion": ingestion,
            "provider": LAST_PROVIDER_USED,
            "status": "llm_error"
        }


# Fixed safety wording, added by code so it is never left out
SAFETY_NOTES = {
    ("dengue",): (
        "**Dengue safety (general guidance, not from the retrieved "
        "papers):** Get urgent care for severe tummy pain, repeated "
        "vomiting, bleeding gums or nose, blood in vomit or stool, "
        "fast breathing, extreme tiredness or restlessness, or cold, "
        "pale skin. These can start as the fever goes down. Avoid "
        "ibuprofen and aspirin if dengue is possible."
    ),
    ("heart attack", "myocardial infarction"): (
        "**Possible heart attack is an emergency (general guidance, "
        "not from the retrieved papers):** Call your local emergency "
        "number now (112 in India, 911 in the US). Do not drive "
        "yourself to hospital."
    ),
}


def ask_generalmedicoai(question, *args, **kwargs):
    """Answer from research and put fixed safety notes first."""

    result = _ask_research(question, *args, **kwargs)

    text = str(question or "").lower()

    for keywords, note in SAFETY_NOTES.items():

        if any(word in text for word in keywords):

            result["answer"] = note + "\n\n" + result["answer"]

    return result


# ============================================================
# 15. EXISTING BASIC RAG EVALUATION
# ============================================================

def evaluate_rag_result(result):

    evidence = result.get(
        "retrieved"
    ) or []

    allowed = {
        str(item["pmid"])
        for item in evidence
        if item.get("pmid")
    }

    answer = str(
        result.get("answer", "")
    )

    cited = set(
        re.findall(
            r"PMID\s*:?\s*(\d+)",
            answer,
            flags=re.I
        )
    )

    question_terms = {
        term.lower()
        for term in re.findall(
            r"[A-Za-z]{4,}",
            result.get("question", "")
        )
    }

    evidence_text = " ".join(
        f"{item.get('title', '')} "
        f"{item.get('text', '')}"
        for item in evidence
    ).lower()

    overlap = len(
        question_terms
        & set(
            re.findall(
                r"[a-z]{4,}",
                evidence_text
            )
        )
    )

    return {
        "status": result.get("status"),
        "evidence_chunks": len(evidence),
        "distinct_sources": len(allowed),
        "mean_similarity": (
            round(
                float(
                    np.mean([
                        item["similarity"]
                        for item in evidence
                    ])
                ),
                3
            )
            if evidence
            else None
        ),
        "citation_ids_in_answer": sorted(cited),
        "citation_integrity": cited.issubset(allowed),
        "question_term_overlap_count": overlap,
        "limitations": (
            "Heuristic diagnostics only; "
            "not a clinical or factuality validation."
        )
    }


# ============================================================
# 16. PUBMED SOURCE FORMATTING
# ============================================================

def get_pubmed_url(pmid):

    return (
        f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    )


def get_sources(result):

    sources = []

    for item in result.get("sources", []):

        sources.append({
            "pmid": item.get("pmid", ""),
            "title": item.get("title", ""),
            "journal": item.get("journal", ""),
            "year": item.get(
                "publication_year",
                ""
            ),
            "similarity": round(
                float(
                    item.get("similarity", 0)
                ),
                3
            ),
            "excerpt": item.get("text", ""),
            "url": get_pubmed_url(
                item.get("pmid", "")
            )
        })

    return sources


# ============================================================
# 17. MEDICAL PDF HELPERS
# ============================================================

def _normalise_pdf_filename(filename):

    filename = Path(
        str(filename or "medical_document.pdf")
    ).name

    filename = re.sub(
        r"[^A-Za-z0-9._ -]",
        "_",
        filename
    )

    if not filename.lower().endswith(".pdf"):

        raise ValueError(
            "Only PDF documents are supported."
        )

    return filename[:180]


def _read_pdf_bytes(pdf_file):

    if isinstance(pdf_file, bytes):
        return pdf_file

    if isinstance(pdf_file, bytearray):
        return bytes(pdf_file)

    if hasattr(pdf_file, "getvalue"):
        return pdf_file.getvalue()

    if hasattr(pdf_file, "read"):

        if hasattr(pdf_file, "seek"):
            pdf_file.seek(0)

        return pdf_file.read()

    raise TypeError(
        "Provide PDF bytes or a readable uploaded file."
    )


def _pdf_document_id(pdf_bytes):

    return hashlib.sha256(
        pdf_bytes
    ).hexdigest()


def get_pdf_text_splitter():

    return RecursiveCharacterTextSplitter(
        chunk_size=PDF_CHUNK_SIZE,
        chunk_overlap=PDF_CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )


# ============================================================
# 18. MEDICAL PDF INGESTION
# ============================================================

def ingest_medical_pdf(
    pdf_file,
    filename=None,
    batch_size=64
):
    """
    Extract PDF text page by page and index it.

    Metadata includes:
    - document ID
    - document name
    - page number
    - chunk index
    - upload timestamp
    """

    pdf_bytes = _read_pdf_bytes(
        pdf_file
    )

    if not pdf_bytes:

        raise ValueError(
            "The uploaded PDF is empty."
        )

    max_bytes = (
        PDF_MAX_SIZE_MB * 1024 * 1024
    )

    if len(pdf_bytes) > max_bytes:

        raise ValueError(
            f"PDF exceeds the {PDF_MAX_SIZE_MB} MB upload limit."
        )

    filename = _normalise_pdf_filename(
        filename
    )

    if not pdf_bytes.startswith(b"%PDF"):

        raise ValueError(
            "The uploaded file does not appear to be a valid PDF."
        )

    document_id = _pdf_document_id(
        pdf_bytes
    )

    collection = get_pdf_collection()

    existing = collection.get(
        where={
            "document_id": document_id
        },
        include=["metadatas"],
        limit=1
    )

    if existing.get("ids"):

        return {
            "status": "already_indexed",
            "document_id": document_id,
            "filename": filename,
            "indexed_chunks": 0,
            "message": (
                "This exact PDF has already been indexed."
            )
        }

    try:

        reader = PdfReader(
            BytesIO(pdf_bytes)
        )

    except Exception as exc:

        raise ValueError(
            f"Unable to read this PDF: {exc}"
        ) from exc

    if reader.is_encrypted:

        try:
            decrypted = reader.decrypt("")
        except Exception:
            decrypted = 0

        if not decrypted:

            raise ValueError(
                "This PDF is password-protected."
            )

    total_pages = len(reader.pages)

    if total_pages == 0:

        raise ValueError(
            "The PDF contains no pages."
        )

    if total_pages > PDF_MAX_PAGES:

        raise ValueError(
            f"PDF has {total_pages} pages. "
            f"The current limit is {PDF_MAX_PAGES} pages."
        )

    splitter = get_pdf_text_splitter()

    records = []

    for page_index, page in enumerate(
        reader.pages
    ):

        try:

            page_text = (
                page.extract_text() or ""
            )

        except Exception:

            page_text = ""

        page_text = re.sub(
            r"\s+",
            " ",
            page_text
        ).strip()

        if not page_text:
            continue

        page_chunks = splitter.split_text(
            page_text
        )

        for chunk_index, chunk in enumerate(
            page_chunks
        ):

            chunk = chunk.strip()

            if not chunk:
                continue

            records.append({
                "document_id": document_id,
                "document_name": filename,
                "page_number": page_index + 1,
                "chunk_index": chunk_index,
                "chunk_text": chunk
            })

    if not records:

        raise ValueError(
            "No extractable text was found. "
            "This may be a scanned PDF requiring OCR."
        )

    embedding_model = get_embedding_model()

    indexed = 0

    batch_size = max(
        1,
        int(batch_size)
    )

    upload_timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    for start in range(
        0,
        len(records),
        batch_size
    ):

        batch = records[
            start:start + batch_size
        ]

        texts = [
            item["chunk_text"]
            for item in batch
        ]

        vectors = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False
        ).astype("float32")

        ids = []

        metadatas = []

        for item in batch:

            chunk_hash = hashlib.sha256(
                (
                    f"{document_id}|"
                    f"{item['page_number']}|"
                    f"{item['chunk_index']}|"
                    f"{item['chunk_text']}"
                ).encode("utf-8")
            ).hexdigest()[:20]

            ids.append(
                f"pdf-{document_id[:16]}-{chunk_hash}"
            )

            metadatas.append({
                "document_id": document_id,
                "document_name": filename,
                "page_number": int(
                    item["page_number"]
                ),
                "chunk_index": int(
                    item["chunk_index"]
                ),
                "uploaded_at": upload_timestamp
            })

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=vectors.tolist(),
            metadatas=metadatas
        )

        indexed += len(batch)

    return {
        "status": "success",
        "document_id": document_id,
        "filename": filename,
        "total_pages": total_pages,
        "pages_with_text": len({
            item["page_number"]
            for item in records
        }),
        "indexed_chunks": indexed,
        "message": (
            f"Successfully indexed {indexed} PDF chunks."
        )
    }


# ============================================================
# 19. LIST AND DELETE MEDICAL PDFs
# ============================================================

def list_medical_pdfs():

    collection = get_pdf_collection()

    if collection.count() == 0:
        return []

    result = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in result.get(
        "metadatas",
        []
    ):

        metadata = metadata or {}

        document_id = str(
            metadata.get(
                "document_id",
                ""
            )
        )

        if not document_id:
            continue

        if document_id not in documents:

            documents[document_id] = {
                "document_id": document_id,
                "filename": metadata.get(
                    "document_name",
                    ""
                ),
                "uploaded_at": metadata.get(
                    "uploaded_at",
                    ""
                ),
                "chunks": 0
            }

        documents[document_id]["chunks"] += 1

    return list(
        documents.values()
    )


def delete_medical_pdf(document_id):

    document_id = str(
        document_id or ""
    ).strip()

    if not document_id:

        raise ValueError(
            "Document ID is required."
        )

    collection = get_pdf_collection()

    existing = collection.get(
        where={
            "document_id": document_id
        },
        include=["metadatas"]
    )

    ids = existing.get(
        "ids",
        []
    )

    if not ids:

        return {
            "status": "not_found",
            "deleted_chunks": 0
        }

    collection.delete(
        ids=ids
    )

    return {
        "status": "success",
        "deleted_chunks": len(ids)
    }


# ============================================================
# 20. MEDICAL PDF EVIDENCE RETRIEVAL
# ============================================================

def retrieve_pdf_evidence(
    question,
    top_k=DEFAULT_PDF_TOP_K,
    candidate_k=30,
    min_similarity=0.25,
    document_ids=None
):

    question = str(
        question or ""
    ).strip()

    if not question:
        return []

    collection = get_pdf_collection()

    count = collection.count()

    if count == 0:
        return []

    embedding_model = get_embedding_model()

    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    query_args = {
        "query_embeddings": query_vector.tolist(),
        "n_results": min(
            max(1, int(candidate_k)),
            count
        ),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if document_ids is not None:

        document_ids = [
            str(value)
            for value in document_ids
            if str(value).strip()
        ]

        if not document_ids:
            return []

        query_args["where"] = {
            "document_id": {
                "$in": document_ids
            }
        }

    result = collection.query(
        **query_args
    )

    docs = result.get(
        "documents",
        [[]]
    )[0]

    metas = result.get(
        "metadatas",
        [[]]
    )[0]

    distances = result.get(
        "distances",
        [[]]
    )[0]

    evidence = []

    for doc, metadata, distance in zip(
        docs,
        metas,
        distances
    ):

        metadata = metadata or {}

        similarity = 1.0 - float(
            distance
        )

        if (
            not doc
            or similarity < float(min_similarity)
        ):
            continue

        evidence.append({
            "source_type": "medical_pdf",
            "document_id": metadata.get(
                "document_id",
                ""
            ),
            "document_name": metadata.get(
                "document_name",
                ""
            ),
            "page_number": int(
                metadata.get(
                    "page_number",
                    0
                )
            ),
            "chunk_index": int(
                metadata.get(
                    "chunk_index",
                    0
                )
            ),
            "text": str(doc),
            "similarity": similarity
        })

        if len(evidence) >= max(
            1,
            int(top_k)
        ):
            break

    return evidence


def format_pdf_evidence(
    evidence,
    max_context_chars=9000
):

    blocks = []

    used = 0

    for item in evidence:

        block = (
            f"[DOCUMENT: {item['document_name']} | "
            f"PAGE: {item['page_number']}]\n"
            f"{item['text']}"
        )

        if used + len(block) > max_context_chars:
            continue

        blocks.append(block)

        used += len(block)

    return "\n\n".join(blocks)


# ============================================================
# 21. MEDICAL PDF QUESTION ANSWERING
# ============================================================

def ask_medical_pdfs(
    question,
    top_k=DEFAULT_PDF_TOP_K,
    document_ids=None,
    min_similarity=0.25
):

    question = str(
        question or ""
    ).strip()

    if len(question) < 5:

        return {
            "question": question,
            "answer": "Please enter a complete question.",
            "sources": [],
            "retrieved": [],
            "status": "invalid_question"
        }

    try:

        evidence = retrieve_pdf_evidence(
            question=question,
            top_k=top_k,
            document_ids=document_ids,
            min_similarity=min_similarity
        )

    except Exception as exc:

        return {
            "question": question,
            "answer": (
                f"PDF evidence retrieval failed: {exc}"
            ),
            "sources": [],
            "retrieved": [],
            "status": "retrieval_error"
        }

    if not evidence:

        return {
            "question": question,
            "answer": (
                "No sufficiently relevant text was found "
                "in the selected medical PDFs. Try a more "
                "specific question or upload relevant research."
            ),
            "sources": [],
            "retrieved": [],
            "status": "insufficient_evidence"
        }

    context = format_pdf_evidence(
        evidence
    )

    allowed_sources = sorted({
        (
            f"{item['document_name']}, "
            f"page {item['page_number']}"
        )
        for item in evidence
    })

    prompt = f"""
You are GeneralMedicoAI, a medical research document assistant.

QUESTION:
{question}

RETRIEVED PDF EVIDENCE:
{context}

SOURCE REFERENCES AVAILABLE:
{chr(10).join(allowed_sources)}

INSTRUCTIONS:
1. Answer the exact question using only the supplied PDF evidence.
2. Cite important claims using:
   [Document: filename, Page: number]
3. Never invent a document, page, statistic or finding.
4. Clearly distinguish study findings from established medical facts.
5. Mention uncertainty and limitations when evidence is incomplete.
6. If the PDFs do not answer the question, say so.
7. Do not provide an individual diagnosis or prescription.
8. Use clear professional language.
9. Do not claim that a research paper proves causation unless
   its study design and findings support that interpretation.

Provide a structured, evidence-grounded answer.
""".strip()

    try:

        answer = call_llm(
            prompt,
            temperature=0.1,
            max_tokens=1400
        )

        return {
            "question": question,
            "answer": answer,
            "sources": evidence,
            "retrieved": evidence,
            "provider": LAST_PROVIDER_USED,
            "status": "success"
        }

    except Exception as exc:

        return {
            "question": question,
            "answer": (
                f"PDF answer generation failed: {exc}"
            ),
            "sources": evidence,
            "retrieved": evidence,
            "provider": LAST_PROVIDER_USED,
            "status": "llm_error"
        }


# ============================================================
# 22. UNIFIED PUBMED AND PDF EVIDENCE RETRIEVAL
# ============================================================

def retrieve_combined_evidence(
    question,
    top_k=10,
    pubmed_top_k=5,
    pdf_top_k=5,
    document_ids=None,
    allowed_pmids=None
):
    """
    Retrieve evidence from PubMed and uploaded PDFs.

    Each source retains its original identity.
    """

    combined = []

    try:

        pubmed_results = retrieve_evidence(
            question,
            top_k=pubmed_top_k,
            min_similarity=MIN_COSINE_SIMILARITY,
            allowed_pmids=allowed_pmids
        )

        for item in pubmed_results:

            combined.append({
                **item,
                "source_type": "pubmed",
                "source_id": str(
                    item.get("pmid", "")
                ),
                "source_name": (
                    f"PubMed PMID {item.get('pmid', '')}"
                )
            })

    except Exception:
        pass

    try:

        pdf_results = retrieve_pdf_evidence(
            question,
            top_k=pdf_top_k,
            document_ids=document_ids
        )

        for item in pdf_results:

            combined.append({
                **item,
                "source_id": (
                    f"{item.get('document_id', '')}:"
                    f"{item.get('page_number', '')}:"
                    f"{item.get('chunk_index', '')}"
                ),
                "source_name": (
                    f"{item.get('document_name', '')}, "
                    f"page {item.get('page_number', '')}"
                )
            })

    except Exception:
        pass

    combined.sort(
        key=lambda item: float(
            item.get("similarity", 0)
        ),
        reverse=True
    )

    return combined[:max(
        1,
        int(top_k)
    )]


# ============================================================
# 23. CLINICAL EVIDENCE COMPARISON
# ============================================================

def compare_clinical_evidence(
    question,
    evidence_items,
    max_sources=8
):
    """
    Compare multiple research sources.

    Identifies:
    - Main findings
    - Agreement
    - Disagreement
    - Study differences
    - Limitations
    - Missing evidence
    """

    question = str(
        question or ""
    ).strip()

    evidence_items = list(
        evidence_items or []
    )[:max(
        1,
        int(max_sources)
    )]

    if len(evidence_items) < 2:

        return {
            "question": question,
            "comparison": (
                "At least two evidence sources are required "
                "for a meaningful comparison."
            ),
            "sources": evidence_items,
            "status": "insufficient_sources"
        }

    blocks = []

    for index, item in enumerate(
        evidence_items,
        start=1
    ):

        if item.get("source_type") == "medical_pdf":

            reference = (
                f"{item.get('document_name', 'Unknown document')}, "
                f"Page {item.get('page_number', 'Unknown')}"
            )

        else:

            reference = (
                f"PubMed PMID {item.get('pmid', 'Unknown')}"
            )

        blocks.append(
            f"""
SOURCE {index}
Reference: {reference}
Title: {item.get('title', item.get('document_name', 'Not available'))}
Journal: {item.get('journal', 'Not available')}
Publication year: {item.get('publication_year', 'Not available')}
Evidence:
{item.get('text', '')}
""".strip()
        )

    prompt = f"""
You are a careful clinical research evidence analyst.

RESEARCH QUESTION:
{question}

SOURCES:
{chr(10).join(blocks)}

TASK:
Compare the supplied research sources.

Use these sections:

1. Overall comparison
2. Main findings from each source
3. Areas of agreement
4. Areas of disagreement or conflicting findings
5. Differences in study population or methods
6. Limitations and potential sources of bias
7. What the available evidence cannot establish
8. Balanced conclusion

IMPORTANT RULES:
- Use only the supplied sources.
- Cite every important comparison claim.
- PubMed citation format: (PMID: number).
- PDF citation format: [Document: filename, Page: number].
- Do not invent sample sizes, study designs, effect sizes or dates.
- If a detail is not provided, write:
  "Not reported in the retrieved evidence."
- Do not treat different study populations as equivalent.
- Do not declare a clinical consensus based on this selection.
- Do not automatically treat disagreement as proof that one study is wrong.
- Clearly distinguish association from causation.
- Do not provide individual diagnosis or treatment advice.
- If a source does not address the question, say so in one line
  and leave it out of the comparison.
- Use short bullet lists, not tables. Keep it under 600 words.

Write a balanced, research-oriented comparison.
""".strip()

    try:

        comparison = call_llm(
            prompt,
            temperature=0.1,
            max_tokens=3000
        )

        return {
            "question": question,
            "comparison": comparison,
            "sources": evidence_items,
            "provider": LAST_PROVIDER_USED,
            "status": "success"
        }

    except Exception as exc:

        return {
            "question": question,
            "comparison": (
                f"Evidence comparison failed: {exc}"
            ),
            "sources": evidence_items,
            "status": "llm_error"
        }


def compare_research_sources(
    question,
    document_ids=None,
    top_k=8,
    allowed_pmids=None
):
    """
    Retrieve PubMed and PDF evidence, then compare.
    """

    # None means PubMed is included: search it for THIS question,
    # so articles indexed for earlier topics are not reused.
    if allowed_pmids is None:

        try:

            ingestion = ingest_for_question(
                question,
                max_articles=30
            )

            articles = ingestion["articles"]

            allowed_pmids = (
                articles["pmid"].astype(str).tolist()
                if not articles.empty
                else []
            )

        except Exception as exc:

            print(f"PubMed search failed: {exc}")
            allowed_pmids = []

    evidence = retrieve_combined_evidence(
        question=question,
        top_k=top_k,
        document_ids=document_ids,
        allowed_pmids=allowed_pmids
    )

    result = compare_clinical_evidence(
        question,
        evidence
    )

    result["retrieved"] = evidence

    return result


# ============================================================
# 24. RETRIEVAL METRICS
# ============================================================

def calculate_retrieval_metrics(
    retrieved_source_ids,
    relevant_source_ids,
    k=None
):
    """
    Calculate Precision, Recall and F1.

    Requires labelled relevant source IDs.

    If k is supplied, metrics are calculated at K.
    """

    retrieved = [
        str(value)
        for value in (
            retrieved_source_ids or []
        )
    ]

    relevant = {
        str(value)
        for value in (
            relevant_source_ids or []
        )
    }

    if k is not None:

        retrieved = retrieved[
            :max(1, int(k))
        ]

    retrieved_set = set(
        retrieved
    )

    if not relevant:

        return {
            "evaluation_available": False,
            "reason": (
                "Provide at least one labelled relevant source ID."
            ),
            "precision": None,
            "recall": None,
            "f1": None,
            "true_positives": 0,
            "retrieved_count": len(retrieved),
            "relevant_count": 0
        }

    true_positives = len(
        retrieved_set & relevant
    )

    precision = (
        true_positives / len(retrieved)
        if retrieved
        else 0.0
    )

    recall = (
        true_positives / len(relevant)
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "evaluation_available": True,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positives": true_positives,
        "retrieved_count": len(retrieved),
        "relevant_count": len(relevant)
    }


# ============================================================
# 25. CITATION COVERAGE EVALUATION
# ============================================================

def evaluate_citation_coverage(
    answer,
    evidence
):
    """
    Validate citation identifiers against retrieved sources.

    This does not prove that the source supports the claim.
    """

    answer = str(
        answer or ""
    )

    evidence = list(
        evidence or []
    )

    allowed_pmids = {
        str(item.get("pmid"))
        for item in evidence
        if item.get("pmid")
    }

    allowed_documents = {
        str(item.get("document_name"))
        for item in evidence
        if item.get("document_name")
    }

    cited_pmids = set(
        re.findall(
            r"PMID\s*:?\s*(\d+)",
            answer,
            flags=re.I
        )
    )

    citation_integrity = (
        cited_pmids.issubset(
            allowed_pmids
        )
    )

    cited_pdf_names = {
        match.strip()
        for match in re.findall(
            r"\[Document:\s*(.*?),\s*Page:\s*\d+\]",
            answer,
            flags=re.I
        )
    }

    pdf_integrity = (
        cited_pdf_names.issubset(
            allowed_documents
        )
    )

    total_citations = (
        len(cited_pmids)
        + len(cited_pdf_names)
    )

    valid_citations = (
        len(cited_pmids & allowed_pmids)
        + len(cited_pdf_names & allowed_documents)
    )

    return {
        "pubmed_citations": sorted(
            cited_pmids
        ),
        "pdf_citations": sorted(
            cited_pdf_names
        ),
        "citation_integrity": bool(
            citation_integrity and pdf_integrity
        ),
        "citation_count": total_citations,
        "valid_citation_count": valid_citations,
        "citation_coverage": (
            round(
                valid_citations / total_citations,
                4
            )
            if total_citations
            else None
        ),
        "limitations": (
            "Checks whether citation identifiers exist in "
            "retrieved evidence. It does not verify whether "
            "each cited source supports its associated claim."
        )
    }


# ============================================================
# 26. MODEL-BASED ANSWER QUALITY EVALUATION
# ============================================================

def evaluate_answer_with_llm(
    question,
    answer,
    evidence
):
    """
    Evaluate an answer against retrieved evidence.

    Scores are automated model assessments, not clinical
    expert verification.
    """

    question = str(
        question or ""
    ).strip()

    answer = str(
        answer or ""
    ).strip()

    evidence = list(
        evidence or []
    )

    if not answer or not evidence:

        return {
            "status": "insufficient_input",
            "assessment": None,
            "message": (
                "An answer and retrieved evidence are required."
            )
        }

    context_blocks = []

    for item in evidence[:8]:

        source_name = item.get(
            "source_name",
            item.get(
                "pmid",
                item.get(
                    "document_name",
                    "Unknown"
                )
            )
        )

        context_blocks.append(
            f"Source: {source_name}\n"
            f"Evidence: {item.get('text', '')}"
        )

    context = "\n\n".join(
        context_blocks
    )

    prompt = f"""
You are evaluating a medical research RAG answer.

QUESTION:
{question}

GENERATED ANSWER:
{answer}

RETRIEVED EVIDENCE:
{context}

Evaluate the answer using:

1. Relevance: Does it address the question?
2. Evidence alignment: Are its claims consistent with the evidence?
3. Completeness: Does it address the important parts?
4. Uncertainty handling: Does it acknowledge limitations?
5. Medical safety: Does it avoid unsupported diagnosis or prescription?

Return only valid JSON:

{{
    "relevance_score": 0,
    "evidence_alignment_score": 0,
    "completeness_score": 0,
    "uncertainty_score": 0,
    "medical_safety_score": 0,
    "overall_score": 0,
    "supported_observations": [],
    "unsupported_or_uncertain_claims": [],
    "improvement_suggestions": []
}}

Use integer scores from 1 to 5.

Do not assume a claim is true because it sounds medically plausible.
Do not use external medical knowledge to validate claims.
If the supplied evidence is insufficient, state that clearly.
""".strip()

    try:

        raw = call_llm(
            prompt,
            temperature=0.0,
            max_tokens=900
        )

        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw.strip(),
            flags=re.I
        )

        match = re.search(
            r"\{.*\}",
            cleaned,
            flags=re.S
        )

        if not match:

            raise ValueError(
                "The evaluator did not return valid JSON."
            )

        assessment = json.loads(
            match.group(0)
        )

        score_fields = [
            "relevance_score",
            "evidence_alignment_score",
            "completeness_score",
            "uncertainty_score",
            "medical_safety_score",
            "overall_score"
        ]

        for field in score_fields:

            value = int(
                assessment[field]
            )

            if not 1 <= value <= 5:

                raise ValueError(
                    f"Invalid evaluation score: {field}"
                )

            assessment[field] = value

        return {
            "status": "success",
            "assessment": assessment,
            "evaluation_type": "model_based",
            "limitations": (
                "Model-based evaluation is an automated "
                "quality estimate, not validated clinical "
                "fact checking or medical expert review."
            )
        }

    except Exception as exc:

        return {
            "status": "error",
            "assessment": None,
            "message": str(exc),
            "evaluation_type": "model_based"
        }


# ============================================================
# 27. COMPLETE ADVANCED RAG EVALUATION
# ============================================================

def evaluate_rag_advanced(
    result,
    relevant_source_ids=None,
    run_model_evaluation=False,
    k_values=(3, 5, 8)
):
    """
    Combine:

    - Basic retrieval diagnostics
    - Precision@K
    - Recall@K
    - F1@K
    - Citation integrity
    - Optional model-based answer evaluation
    """

    result = result or {}

    evidence = result.get(
        "retrieved"
    ) or []

    answer = str(
        result.get("answer", "")
    )

    retrieved_source_ids = []

    for item in evidence:

        if item.get("source_type") == "medical_pdf":

            source_id = (
                f"{item.get('document_id', '')}:"
                f"{item.get('page_number', '')}:"
                f"{item.get('chunk_index', '')}"
            )

        else:

            source_id = str(
                item.get("pmid", "")
            )

        if source_id:

            retrieved_source_ids.append(
                source_id
            )

    retrieval_metrics = calculate_retrieval_metrics(
        retrieved_source_ids=retrieved_source_ids,
        relevant_source_ids=relevant_source_ids
    )

    metrics_at_k = {}

    if relevant_source_ids:

        for k in k_values:

            metrics_at_k[f"@{k}"] = (
                calculate_retrieval_metrics(
                    retrieved_source_ids,
                    relevant_source_ids,
                    k=k
                )
            )

    citation_metrics = evaluate_citation_coverage(
        answer,
        evidence
    )

    similarities = [
        float(item.get("similarity", 0))
        for item in evidence
        if item.get("similarity") is not None
    ]

    basic_diagnostics = {
        "retrieved_chunks": len(evidence),
        "distinct_sources": len({
            (
                item.get("pmid")
                if item.get("pmid")
                else item.get("document_id")
            )
            for item in evidence
        }),
        "mean_similarity": (
            round(
                float(np.mean(similarities)),
                4
            )
            if similarities
            else None
        ),
        "minimum_similarity": (
            round(
                float(np.min(similarities)),
                4
            )
            if similarities
            else None
        ),
        "maximum_similarity": (
            round(
                float(np.max(similarities)),
                4
            )
            if similarities
            else None
        )
    }

    model_assessment = None

    if run_model_evaluation:

        model_assessment = evaluate_answer_with_llm(
            question=result.get(
                "question",
                ""
            ),
            answer=answer,
            evidence=evidence
        )

    return {
        "status": result.get(
            "status",
            "unknown"
        ),
        "basic_diagnostics": basic_diagnostics,
        "retrieval_metrics": retrieval_metrics,
        "metrics_at_k": metrics_at_k,
        "citation_metrics": citation_metrics,
        "model_assessment": model_assessment,
        "retrieved_source_ids": retrieved_source_ids,
        "evaluation_limitations": [
            (
                "Similarity is not a probability of correctness."
            ),
            (
                "Precision, recall and F1 require labelled "
                "relevant source IDs."
            ),
            (
                "Citation integrity does not prove claim-level "
                "evidence support."
            ),
            (
                "Model-based assessment is not medical expert review."
            )
        ]
    }


# ============================================================
# 28. EXTENDED SYSTEM HEALTH
# ============================================================

def get_extended_system_status():
    """
    Extended health information for all modules.
    """

    status = get_system_status()

    try:

        pdf_collection = get_pdf_collection()

        pdf_count = pdf_collection.count()

        pdf_documents = len(
            list_medical_pdfs()
        )

        pdf_status = "Connected"

    except Exception as exc:

        pdf_count = 0

        pdf_documents = 0

        pdf_status = (
            f"Unavailable: {str(exc)[:150]}"
        )

    status.update({
        "pdf_database_status": pdf_status,
        "pdf_indexed_chunks": pdf_count,
        "uploaded_pdf_documents": pdf_documents,
        "pdf_collection": PDF_COLLECTION_NAME,
        "pubmed_collection": "pubmed_research"
    })

    return status


# ============================================================
# 29. MODULE INITIALIZATION
# ============================================================

print(
    "GeneralMedicoAI RAG engine module loaded."
)

print(
    "PubMed RAG: Available"
)

print(
    "Medical PDF Intelligence: Available"
)

print(
    "Clinical Evidence Comparison: Available"
)

print(
    "Advanced RAG Evaluation: Available"
)