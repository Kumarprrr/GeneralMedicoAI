"""
GENERALMEDICOAI
Clinical Research Intelligence Platform
Professional Streamlit Application

Theme: Cyprus (#004743) + Cloud White (#FAFAFA)
Typography: Serif
"""

import sys
import html
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.express as px


# ============================================================
# 1. PATHS AND ENGINE
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
ASSET_DIR = APP_DIR / "assets"
BACKGROUND_IMAGE = ASSET_DIR / "generalmedicoai_background.webp"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import api_client as engine

st.markdown("""
<style>
[data-testid="stMarkdownContainer"] table {
    width: 100%;
    border-collapse: collapse;
    color: #1f2937 !important;
    background-color: #ffffff !important;
}

[data-testid="stMarkdownContainer"] table th {
    background-color: #e8eef7 !important;
    color: #172554 !important;
    font-weight: 700 !important;
    border: 1px solid #9ca3af !important;
    padding: 12px !important;
    text-align: left !important;
}

[data-testid="stMarkdownContainer"] table td {
    color: #1f2937 !important;
    background-color: #ffffff !important;
    border: 1px solid #9ca3af !important;
    padding: 12px !important;
    line-height: 1.6 !important;
    vertical-align: top !important;
}

[data-testid="stMarkdownContainer"] table tr:nth-child(even) td {
    background-color: #f3f6fa !important;
}
</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="GeneralMedicoAI | Clinical Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. DESIGN SYSTEM
# ============================================================

if BACKGROUND_IMAGE.exists():
    import base64

    encoded_background = base64.b64encode(
        BACKGROUND_IMAGE.read_bytes()
    ).decode("utf-8")

    background_css = f"""
        background-image:
            linear-gradient(
                rgba(250,250,250,.91),
                rgba(250,250,250,.94)
            ),
            url("data:image/webp;base64,{encoded_background}");
    """
else:
    background_css = "background: #FAFAFA;"


st.markdown(
    f"""
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@400;500;600;700;800&display=swap'
    );

    :root {{
        --cyprus: #004743;
        --cyprus-dark: #003632;
        --cloud: #FAFAFA;
        --surface: rgba(255,255,255,.94);
        --surface-soft: rgba(242,247,246,.96);
        --border: #d7e4e1;
        --text: #123b38;
        --muted: #58716e;
        --accent: #087e76;
        --accent-light: #dff1ed;
        --gold: #a77935;
        --danger: #b94a55;
    }}

    html, body, [class*="css"],
    [data-testid="stAppViewContainer"],
    [data-testid="stSidebar"],
    input, textarea, button, select {{
        font-family: 'Source Serif 4', serif !important;
    }}

    .stApp {{
        {background_css}
        background-size: cover;
        background-position: center center;
        background-attachment: fixed;
        color: var(--text);
    }}

    [data-testid="stHeader"] {{
        background: rgba(250,250,250,.78);
    }}

    [data-testid="stMainBlockContainer"] {{
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }}

    #MainMenu, footer {{ visibility: hidden; }}

    h1,h2,h3,h4,h5,h6 {{
        font-family: 'Source Serif 4', serif !important;
        color: var(--cyprus) !important;
        letter-spacing: -.35px;
    }}

    h1 {{ font-size: 36px !important; font-weight: 800 !important; }}
    h2 {{ font-size: 28px !important; font-weight: 800 !important; }}
    h3 {{ font-size: 22px !important; font-weight: 700 !important; }}

    p, label, li {{
        color: var(--text);
        font-size: 16px;
        line-height: 1.65;
    }}

    [data-testid="stMarkdownContainer"] {{
         font-size: 16px !important;
    }}

    [data-testid="stMarkdownContainer"] {{
        font-family: 'Source Serif 4', serif !important;
    }}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(
            180deg, #004743 0%, #003632 100%
        );
        border-right: 1px solid rgba(255,255,255,.18);
    }}

    section[data-testid="stSidebar"] > div {{
        padding: 1.5rem 1.05rem;
    }}

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
        color: #f5fbfa !important;
    }}

    .brand {{
        display:flex;
        align-items:center;
        gap:12px;
        padding:8px 2px 22px;
        border-bottom:1px solid rgba(255,255,255,.2);
        margin-bottom:20px;
    }}

    .brand-symbol {{
        height:47px;
        width:47px;
        min-width:47px;
        border-radius:15px;
        display:flex;
        align-items:center;
        justify-content:center;
        font-size:25px;
        color:var(--cyprus);
        background:#FAFAFA;
        box-shadow:0 7px 24px rgba(0,0,0,.15);
    }}

    .brand-title {{
        font-size:17px;
        font-weight:800;
        color:#FAFAFA;
    }}

    .brand-caption {{
        font-size:10px;
        letter-spacing:1.2px;
        color:#c5dfda;
        text-transform:uppercase;
        margin-top:4px;
    }}

    .side-label {{
        color:#b8d7d1;
        font-size:11px;
        font-weight:800;
        letter-spacing:1.4px;
        text-transform:uppercase;
        margin:22px 0 9px 5px;
    }}

    section[data-testid="stSidebar"] .stButton > button {{
        text-align:left;
        justify-content:flex-start;
        width:100%;
        background:transparent;
        color:#f2f8f7;
        border:1px solid transparent;
        border-radius:11px;
        padding:9px 13px;
        font-size:16px;
        font-weight:700;
    }}

    section[data-testid="stSidebar"] .stButton > button:hover {{
        color:#fff;
        background:rgba(250,250,250,.12);
        border-color:rgba(250,250,250,.25);
    }}

    section[data-testid="stSidebar"] [data-testid="stExpander"] {{
        background:rgba(255,255,255,.07);
        border:1px solid rgba(255,255,255,.18);
        border-radius:12px;
    }}

    .hero {{
        position:relative;
        overflow:hidden;
        padding:36px 38px;
        border-radius:23px;
        margin-bottom:25px;
        background:linear-gradient(
            115deg, #004743 0%, #075b54 65%, #0b6a61 100%
        );
        border:1px solid rgba(0,71,67,.2);
        box-shadow:0 15px 45px rgba(0,50,46,.13);
    }}

    .hero:after {{
        content:"✚";
        position:absolute;
        right:55px;
        top:-35px;
        font-size:175px;
        color:rgba(250,250,250,.07);
        pointer-events:none;
    }}

    .hero-eyebrow {{
        color:#bce7df;
        font-size:11px;
        font-weight:800;
        letter-spacing:2px;
        text-transform:uppercase;
        margin-bottom:13px;
    }}

    .hero-title {{
        position:relative;
        z-index:1;
        font-size:clamp(27px,3.6vw,41px);
        line-height:1.2;
        font-weight:800;
        color:#FAFAFA;
        letter-spacing:-.7px;
        margin-bottom:12px;
        max-width:850px;
    }}

    .hero-description {{
        position:relative;
        z-index:1;
        max-width:760px;
        color:#e0f0ed;
        font-size:14px;
        line-height:1.85;
    }}

    .metric-card {{
        background:linear-gradient(145deg,#fff,#edf5f3);
        border:1px solid var(--border);
        border-radius:17px;
        padding:20px 21px;
        min-height:130px;
        box-shadow:0 5px 20px rgba(0,71,67,.05);
    }}

    .metric-label {{
        color:var(--muted);
        text-transform:uppercase;
        font-size:11px;
        font-weight:750;
        letter-spacing:1px;
    }}

    .metric-value {{
        color:var(--cyprus);
        font-size:29px;
        font-weight:800;
        margin-top:13px;
        overflow-wrap:anywhere;
    }}

    .metric-foot {{
        color:#718984;
        font-size:11px;
        margin-top:5px;
    }}

    .surface {{
        background:var(--surface);
        border:1px solid var(--border);
        border-radius:17px;
        padding:22px;
        margin:12px 0;
    }}

    .surface-heading {{
        color:var(--cyprus);
        font-size:17px;
        font-weight:800;
        margin-bottom:7px;
    }}

    .surface-description {{
        color:var(--muted);
        font-size:13px;
        line-height:1.7;
    }}

    .eyebrow {{
        color:var(--accent);
        font-size:11px;
        letter-spacing:1.5px;
        font-weight:800;
        text-transform:uppercase;
        margin-bottom:8px;
    }}

    .source-card {{
        background:linear-gradient(120deg,#f3f8f7,#fff);
        border:1px solid var(--border);
        border-radius:13px;
        padding:17px;
        margin:8px 0;
    }}

    .source-title {{
        color:var(--cyprus);
        font-size:14px;
        font-weight:750;
        line-height:1.6;
    }}

    .source-meta {{
        color:var(--muted);
        font-size:11px;
        line-height:1.8;
        margin-top:7px;
    }}

    .source-link {{
        display:inline-block;
        margin-top:10px;
        color:var(--accent) !important;
        font-size:11px;
        font-weight:800;
        text-decoration:none;
    }}

    .pill {{
        display:inline-block;
        border:1px solid rgba(250,250,250,.35);
        color:#fff;
        background:rgba(250,250,250,.12);
        padding:6px 11px;
        border-radius:20px;
        font-size:10px;
        font-weight:800;
    }}

    .disclaimer {{
        background:#fff9ed;
        border:1px solid #eadbbd;
        border-left:3px solid #b78a45;
        border-radius:9px;
        padding:13px 16px;
        color:#594a32;
        font-size:12px;
        line-height:1.8;
        margin-top:22px;
    }}

    .welcome-card {{
        padding:25px;
        border-radius:18px;
        border:1px solid #cfe3de;
        background:linear-gradient(
            120deg,
            rgba(225,242,237,.96),
            rgba(255,255,255,.96)
        );
        margin:18px 0;
    }}

    .welcome-title {{
        font-size:20px;
        font-weight:800;
        color:var(--cyprus);
        margin-bottom:7px;
    }}

    .welcome-text {{
        color:var(--muted);
        font-size:13px;
        line-height:1.8;
    }}

    .stButton > button,
    .stDownloadButton > button {{
        border-radius:11px;
        min-height:42px;
        border:1px solid #c8dbd6;
        background:#fff;
        color:var(--cyprus);
        font-family:'Source Serif 4', serif !important;
        font-size:13px;
        font-weight:700;
        transition:all .2s ease;
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        color:#fff;
        border-color:var(--cyprus);
        background:var(--cyprus);
    }}

    .stButton > button[kind="primary"] {{
        background:var(--cyprus);
        color:#fff;
        border:1px solid var(--cyprus);
    }}

    .stButton > button[kind="primary"]:hover {{
        background:#08635c;
        color:#fff;
    }}

    .stTextInput input,
    .stTextArea textarea,
    .stChatInput textarea {{
        background:#fff !important;
        color:var(--text) !important;
        border:1px solid #cbded9 !important;
        border-radius:12px !important;
        font-family:'Source Serif 4', serif !important;
        font-size:14px !important;
    }}

    div[data-baseweb="select"] > div {{
        background:#fff;
        border-color:#cbded9;
        border-radius:10px;
        font-family:'Source Serif 4', serif !important;
    }}

    .stTabs [data-baseweb="tab"] {{
        color:var(--muted);
        font-family:'Source Serif 4', serif !important;
        font-size:13px;
        font-weight:700;
    }}

    .stTabs [aria-selected="true"] {{
        color:var(--cyprus) !important;
    }}

    [data-testid="stExpander"] {{
        border:1px solid var(--border);
        border-radius:13px;
        background:rgba(255,255,255,.88);
    }}

    [data-testid="stChatMessage"] {{
        background:rgba(255,255,255,.94);
        border:1px solid var(--border);
        border-radius:16px;
        padding:15px;
        margin:12px 0;
    }}

    [data-testid="stDataFrame"] {{
        border:1px solid var(--border);
        border-radius:12px;
        overflow:hidden;
    }}

    .footer {{
        text-align:center;
        border-top:1px solid var(--border);
        margin-top:50px;
        padding:24px 0 8px;
        color:#66817c;
        font-size:11px;
        line-height:2;
        letter-spacing:1px;
    }}
    @media(max-width:768px) {{
        [data-testid="stMainBlockContainer"] {{
            padding:1rem 1rem 2rem;
        }}
        .hero {{ padding:25px 21px; }}
        .hero:after {{ right:5px; font-size:100px; }}
        .metric-card {{ padding:15px; }}
    }}

    section[data-testid="stSidebar"] .brand-title {{
        font-size:22px;          /* GeneralMedicoAI */
    }}

    section[data-testid="stSidebar"] .brand-caption {{
        font-size:13px;          /* Clinical Research Intelligence */
    }}

    section[data-testid="stSidebar"] .side-label {{
        font-size:14px;          /* Research workspace, Conversations, Platform status */
    }}

    section[data-testid="stSidebar"] .disclaimer {{
        font-size:15px;          /* Medical information notice */
        line-height:1.7;
    }}

    /* ========================================================
       FORM CONTROLS — CONSISTENT LIGHT THEME
       ======================================================== */

    /* Chat composer: clean white card with balanced spacing */
    [data-testid="stChatInput"] {{
        background: #ffffff !important;
        border: 1px solid #c7d9d5 !important;
        border-radius: 18px !important;
        padding: 8px 10px !important;
        box-shadow: 0 5px 18px rgba(0, 71, 67, .08) !important;
        overflow: visible !important;
    }}

    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] form,
    [data-testid="stChatInput"] [data-baseweb="textarea"] {{
        background: #ffffff !important;
        border: 0 !important;
        border-radius: 14px !important;
        box-shadow: none !important;
    }}

    [data-testid="stChatInput"] textarea {{
        min-height: 54px !important;
        max-height: 160px !important;
        padding: 14px 16px !important;
        background: #ffffff !important;
        color: #123b38 !important;
        caret-color: #004743 !important;
        border: 0 !important;
        border-radius: 14px !important;
        font-size: 15px !important;
        line-height: 1.5 !important;
        box-shadow: none !important;
    }}

    [data-testid="stChatInput"] button {{
        background: #004743 !important;
        color: #ffffff !important;
        border: 1px solid #004743 !important;
        border-radius: 11px !important;
        min-width: 40px !important;
        min-height: 40px !important;
        transition: background .2s ease, transform .2s ease !important;
    }}

    [data-testid="stChatInput"] button:hover {{
        background: #08635c !important;
        border-color: #08635c !important;
        color: #ffffff !important;
    }}

    [data-testid="stChatInput"] button:focus,
    [data-testid="stChatInput"] button:active {{
        background: #003632 !important;
        border-color: #003632 !important;
        color: #ffffff !important;
        box-shadow: 0 0 0 3px rgba(8, 126, 118, .16) !important;
    }}

    /* All text fields use readable text and placeholder contrast */
    .stTextInput input,
    .stTextArea textarea,
    [data-testid="stChatInput"] textarea,
    input[type="text"],
    input[type="search"],
    textarea {{
        background-color: #ffffff !important;
        color: #123b38 !important;
        caret-color: #004743 !important;
        border-color: #c7d9d5 !important;
    }}

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder,
    input::placeholder,
    textarea::placeholder {{
        color: #718783 !important;
        -webkit-text-fill-color: #718783 !important;
        opacity: 1 !important;
    }}

    .stTextInput input:focus,
    .stTextArea textarea:focus,
    [data-testid="stChatInput"] textarea:focus,
    input:focus,
    textarea:focus {{
        border-color: #087e76 !important;
        box-shadow: 0 0 0 2px rgba(8, 126, 118, .12) !important;
        outline: none !important;
    }}

    /* Suggested-topic buttons: readable in normal, hover and focus states */
    .stButton > button,
    .stButton > button p,
    .stButton > button span,
    .stButton > button div {{
        color: #004743 !important;
    }}

    .stButton > button:hover,
    .stButton > button:hover p,
    .stButton > button:hover span,
    .stButton > button:hover div {{
        color: #ffffff !important;
    }}

    .stButton > button:focus,
    .stButton > button:active,
    .stButton > button:focus-visible {{
        color: #ffffff !important;
        background: #004743 !important;
        border-color: #004743 !important;
        outline: none !important;
        box-shadow: 0 0 0 3px rgba(8, 126, 118, .16) !important;
    }}

    .stButton > button:focus p,
    .stButton > button:focus span,
    .stButton > button:focus div,
    .stButton > button:active p,
    .stButton > button:active span,
    .stButton > button:active div {{
        color: #ffffff !important;
    }}

    /* File uploader: replace dark dropzone with a light surface */
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderDropzone"] > div {{
        background: #f5faf8 !important;
        color: #123b38 !important;
        border: 1px dashed #9bbdb5 !important;
        border-radius: 14px !important;
    }}

    [data-testid="stFileUploader"] section:hover,
    [data-testid="stFileUploaderDropzone"]:hover {{
        background: #edf6f3 !important;
        border-color: #087e76 !important;
    }}

    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] p {{
        color: #315b55 !important;
    }}

    [data-testid="stFileUploader"] button {{
        background: #ffffff !important;
        color: #004743 !important;
        border: 1px solid #a9c6bf !important;
        border-radius: 10px !important;
    }}

    [data-testid="stFileUploader"] button:hover {{
        background: #004743 !important;
        color: #ffffff !important;
        border-color: #004743 !important;
    }}

    /* Slider labels and values remain legible */
    [data-testid="stSlider"] [data-testid="stTickBar"] + div,
    [data-testid="stSlider"] p,
    [data-testid="stSlider"] label {{
        color: #123b38 !important;
    }}

    /* Keep widget surfaces light even when the browser/system is dark */
    [data-baseweb="input"],
    [data-baseweb="textarea"],
    [data-baseweb="select"] > div {{
        background: #ffffff !important;
        color: #123b38 !important;
    }}

    /* Readable text on dark primary buttons */
    [data-testid="stMain"] button[kind="primary"],
    [data-testid="stMain"] button[kind="primary"] * {{
        color:#ffffff !important;
    }}

    /* Readable message boxes and expander headers */
    [data-testid="stAlert"] * {{
        color:#f4fbf9 !important;
    }}
    [data-testid="stAlertContainer"] {{
        background-color:#0f3d37 !important;
    }}
    section.main [data-testid="stExpander"] summary,
    [data-testid="stMain"] [data-testid="stExpander"] summary {{
        background:#e6f1ee !important;
    }}
    [data-testid="stMain"] [data-testid="stExpander"] summary * {{
        color:#123b38 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "page": "AI Medical Assistant",
    "messages": [],
    "conversations": [],
    "current_conversation": None,
    "last_result": None,
    "last_evaluation": None,
    "advanced_evaluation": None,
    "comparison_result": None,
    "pdf_qa_result": None,
    "research_history": [],
    "total_questions": 0,
    "total_success": 0,
    "total_sources": 0,
    "research_results": None,
    "research_query": "",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 4. REUSABLE COMPONENTS
# ============================================================

def safe_text(value):
    return html.escape(
        str(value if value is not None else "")
    )


def show_hero(eyebrow, title, description):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-eyebrow">{safe_text(eyebrow)}</div>
            <div class="hero-title">{safe_text(title)}</div>
            <div class="hero-description">{safe_text(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def add_metric(label, value, foot):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{safe_text(label)}</div>
            <div class="metric-value">{safe_text(value)}</div>
            <div class="metric-foot">{safe_text(foot)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(eyebrow, title, description=None):
    desc = (
        f'<div class="surface-description">{safe_text(description)}</div>'
        if description else ""
    )

    st.markdown(
        f"""
        <div style="margin:28px 0 15px;">
            <div class="eyebrow">{safe_text(eyebrow)}</div>
            <div style="
                font-family:serif;
                font-size:21px;
                font-weight:800;
                color:#004743;
            ">
                {safe_text(title)}
            </div>
            {desc}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources):
    if not sources:
        st.info("No research sources were returned.")
        return

    for index, source in enumerate(sources, start=1):

        source_type = source.get("source_type", "pubmed")

        if source_type == "medical_pdf":
            title = source.get("document_name", "Medical PDF")
            reference = (
                f"Page {source.get('page_number', 'N/A')}"
            )
            link = None
        else:
            title = source.get("title", "Untitled article")
            pmid = str(source.get("pmid", "N/A"))
            reference = f"PMID: {pmid}"
            link = (
                engine.get_pubmed_url(pmid)
                if pmid != "N/A" else None
            )

        similarity = source.get("similarity", 0)

        try:
            similarity = float(similarity or 0)
        except (TypeError, ValueError):
            similarity = 0.0

        with st.expander(
            f"{index:02d} · {title}"
        ):
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-title">
                        {safe_text(title)}
                    </div>
                    <div class="source-meta">
                        Source: {safe_text(source_type)}
                        · {safe_text(reference)}
                    </div>
                    <div class="source-meta">
                        Retrieval similarity: {similarity:.3f}
                    </div>
                    {
                        (
                            f'<a class="source-link" href="{safe_text(link)}" '
                            'target="_blank" rel="noopener noreferrer">'
                            'EXPLORE ORIGINAL PUBMED ARTICLE ↗</a>'
                        )
                        if link else ""
                    }
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.write(source.get("text", ""))


def create_new_chat():
    if st.session_state.messages:
        first_message = (
            st.session_state.messages[0].get(
                "content", "Medical research"
            )
        )

        st.session_state.conversations.append({
            "name": first_message[:55],
            "messages": list(st.session_state.messages),
            "created": datetime.now().strftime(
                "%d %b %Y, %H:%M"
            ),
        })

    st.session_state.messages = []
    st.session_state.current_conversation = None
    st.session_state.last_result = None
    st.session_state.last_evaluation = None


def load_conversation(index):
    conversation = st.session_state.conversations[index]

    st.session_state.messages = list(
        conversation["messages"]
    )

    st.session_state.current_conversation = index
    st.session_state.last_result = None
    st.session_state.last_evaluation = None

    for message in reversed(st.session_state.messages):
        if (
            message.get("role") == "assistant"
            and message.get("result")
        ):
            st.session_state.last_result = message["result"]

            try:
                st.session_state.last_evaluation = (
                    engine.evaluate_rag_result(
                        message["result"]
                    )
                )
            except Exception:
                st.session_state.last_evaluation = None

            break


# ============================================================
# 5. PUBMED QUESTION PROCESSING
# ============================================================

def process_question(question):
    question = question.strip()

    if not question:
        return

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    st.session_state.total_questions += 1

    result = None

    with st.status(
        "Preparing your medical research report...",
        expanded=True
    ) as status:

        try:
            status.write(
                "01 · Searching relevant PubMed literature"
            )

            status.write(
                "02 · Processing and cleaning research articles"
            )

            result = engine.ask_generalmedicoai(
                question=question,
                top_k=8,
                max_articles=60,
                auto_ingest=True,
            )

            status.write(
                "03 · Retrieving relevant evidence from ChromaDB"
            )

            status.write(
                "04 · Generating an evidence-grounded response"
            )

            if result.get("status") == "success":
                status.update(
                    label="Research report generated successfully",
                    state="complete",
                    expanded=False,
                )
                st.session_state.total_success += 1
            else:
                status.update(
                    label="Research completed with a warning",
                    state="error",
                    expanded=True,
                )

            sources = result.get("sources", [])

            unique_sources = {
                str(item.get("pmid"))
                for item in sources
                if item.get("pmid")
            }

            st.session_state.total_sources += len(
                unique_sources
            )

            st.session_state.last_result = result

            try:
                st.session_state.last_evaluation = (
                    engine.evaluate_rag_result(result)
                )
            except Exception:
                st.session_state.last_evaluation = None

            st.session_state.research_history.append({
                "question": question,
                "status": result.get("status", "unknown"),
                "sources": len(unique_sources),
                "provider": result.get(
                    "provider", "Unavailable"
                ),
                "timestamp": datetime.now().strftime(
                    "%d %b %Y %H:%M"
                ),
            })

        except Exception as exc:
            status.update(
                label="Unable to complete the research request",
                state="error",
                expanded=True,
            )

            result = {
                "question": question,
                "answer": f"Research request failed: {exc}",
                "sources": [],
                "retrieved": [],
                "status": "error",
            }

            st.session_state.last_result = result
            st.session_state.last_evaluation = None

            st.error(f"Technical details: {exc}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result.get(
            "answer", "No answer was generated."
        ),
        "result": result,
    })


# ============================================================
# 6. SIDEBAR
# ============================================================

PAGES = [
    ("AI Medical Assistant", "◈"),
    ("Medical Research", "⌕"),
    ("Evidence Explorer", "▤"),
    ("Medical PDF Intelligence", "▧"),
    ("Clinical Evidence Comparison", "⇄"),
    ("RAG Analytics", "▥"),
    ("Evaluation Center", "◎"),
    ("Advanced RAG Quality Monitor", "◉"),
    ("System Health", "⚙"),
]

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-symbol">✚</div>
            <div>
                <div class="brand-title">GeneralMedicoAI</div>
                <div class="brand-caption">
                    Clinical Research Intelligence
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="side-label">Research workspace</div>',
        unsafe_allow_html=True,
    )

    for page_name, icon in PAGES:
        prefix = (
            "●"
            if st.session_state.page == page_name
            else icon
        )

        if st.button(
            f"{prefix}  {page_name}",
            key=f"navigation_{page_name}",
            use_container_width=True,
        ):
            st.session_state.page = page_name
            st.rerun()

    st.markdown(
        '<div class="side-label">Conversations</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "＋  Start new conversation",
        type="primary",
        use_container_width=True,
    ):
        create_new_chat()
        st.session_state.page = "AI Medical Assistant"
        st.rerun()

    if st.session_state.conversations:
        with st.expander(
            "Recent research sessions",
            expanded=False
        ):
            for index, conversation in enumerate(
                reversed(st.session_state.conversations)
            ):
                actual_index = (
                    len(st.session_state.conversations)
                    - 1
                    - index
                )

                if st.button(
                    conversation["name"],
                    key=f"conversation_{actual_index}",
                    use_container_width=True,
                ):
                    load_conversation(actual_index)
                    st.session_state.page = "AI Medical Assistant"
                    st.rerun()

    st.markdown("---")

    st.markdown(
        '<div class="side-label">Platform status</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<span class="pill">● RESEARCH WORKSPACE</span>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer">
            <b>Medical information notice</b><br>
            This platform supports medical literature exploration.
            It does not provide diagnoses, prescriptions or
            emergency medical care.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("GeneralMedicoAI · Version 3.0")


# ============================================================
# 7. PAGE ROUTING
# ============================================================

page = st.session_state.page


# ============================================================
# 8. AI MEDICAL ASSISTANT
# ============================================================

if page == "AI Medical Assistant":

    show_hero(
        "YOUR INTELLIGENT MEDICAL RESEARCH PARTNER",
        "Research medicine. Discover evidence.",
        "Explore scientific literature with PubMed retrieval, "
        "semantic search and AI-generated research summaries. "
        "Every research session is designed around traceable evidence.",
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        add_metric(
            "Questions researched",
            st.session_state.total_questions,
            "This session",
        )

    with c2:
        add_metric(
            "Successful responses",
            st.session_state.total_success,
            "Generated research answers",
        )

    with c3:
        add_metric(
            "Unique research sources",
            st.session_state.total_sources,
            "Accumulated PubMed references",
        )

    section_heading(
        "AI RESEARCH ASSISTANT",
        "Medical intelligence workspace",
        "Ask a question or explore a suggested research direction.",
    )

    if not st.session_state.messages:

        st.markdown(
            """
            <div class="welcome-card">
                <div class="eyebrow">
                    WELCOME TO GENERALMEDICOAI
                </div>
                <div class="welcome-title">
                    What would you like to understand today?
                </div>
                <div class="welcome-text">
                    Start a medical research conversation.
                    The system will search scientific literature,
                    retrieve relevant passages and generate an
                    evidence-oriented summary.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Explore a research topic**")

        suggestions = [
            "What are the symptoms of lung cancer?",
            "What are the risk factors for type 2 diabetes?",
            "What are the common complications of hypertension?",
            "What does current research say about heart failure?",
        ]

        suggestion_cols = st.columns(2)

        for index, suggestion in enumerate(suggestions):
            with suggestion_cols[index % 2]:
                if st.button(
                    f"✦  {suggestion}",
                    key=f"suggestion_{index}",
                    use_container_width=True,
                ):
                    process_question(suggestion)
                    st.rerun()

    for message in st.session_state.messages:

        is_user = message["role"] == "user"

        with st.chat_message(
            message["role"],
            avatar="👤" if is_user else "🧬",
        ):
            st.markdown(message["content"])

            if not is_user and message.get("result"):

                answer_result = message["result"]
                sources = answer_result.get("sources", [])

                if sources:
                    with st.expander(
                        f"Explore research evidence · {len(sources)} passages"
                    ):
                        render_sources(sources)

                if answer_result.get("provider"):
                    st.caption(
                        f"Generated using {answer_result['provider']} · "
                        "Research assistance, not clinical diagnosis"
                    )

    question = st.chat_input(
        "Ask a medical research question..."
    )

    if question:
        process_question(question)
        st.rerun()

    st.markdown(
        """
        <div class="disclaimer">
            <b>Research limitation:</b> AI-generated summaries
            can contain errors or omit relevant evidence.
            Retrieved similarity scores indicate retrieval relevance,
            not clinical certainty. Always verify original publications
            and consult qualified healthcare professionals.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 9. MEDICAL RESEARCH
# ============================================================

elif page == "Medical Research":

    show_hero(
        "SCIENTIFIC LITERATURE DISCOVERY",
        "Medical Research Library",
        "Discover scientific publications from PubMed and build "
        "a focused collection of research articles.",
    )

    section_heading(
        "PUBMED DISCOVERY",
        "Search the medical literature",
        "Enter a medical topic to retrieve relevant publications.",
    )

    with st.container(border=True):

        query = st.text_input(
            "Research topic",
            placeholder="Example: lung cancer symptoms and diagnosis",
            key="pubmed_search_query",
        )

        article_limit = st.select_slider(
            "Maximum articles to retrieve",
            options=[10, 20, 30, 40, 60, 100],
            value=30,
        )

        if st.button(
            "⌕  Search PubMed",
            type="primary",
            use_container_width=True,
        ):

            if not query.strip():
                st.warning("Please enter a research topic.")

            else:
                with st.spinner(
                    "Discovering scientific publications..."
                ):
                    try:
                        search_query = engine.generate_pubmed_query(
                            query
                        )

                        pmids = engine.search_pubmed(
                            search_query,
                            article_limit,
                        )

                        articles = engine.fetch_pubmed_articles(
                            pmids
                        )

                        cleaned = engine.clean_articles(
                            articles
                        )

                        st.session_state.research_results = cleaned
                        st.session_state.research_query = query

                        st.success(
                            f"Retrieved {len(cleaned)} unique research articles."
                        )

                    except Exception as exc:
                        st.error(
                            f"PubMed search failed: {exc}"
                        )

    results = st.session_state.research_results

    if results is not None:

        section_heading(
            "DISCOVERY RESULTS",
            "Research collection",
            f"Search topic: {st.session_state.research_query}",
        )

        if results.empty:
            st.info(
                "No articles containing abstracts were found."
            )

        else:
            a, b, c = st.columns(3)

            with a:
                add_metric(
                    "Articles",
                    len(results),
                    "Retrieved records",
                )

            with b:
                count = (
                    results["journal"].nunique()
                    if "journal" in results.columns
                    else 0
                )

                add_metric(
                    "Journals",
                    count,
                    "Publication sources",
                )

            with c:
                count = (
                    results["publication_year"].nunique()
                    if "publication_year" in results.columns
                    else 0
                )

                add_metric(
                    "Publication years",
                    count,
                    "Year diversity",
                )

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "pmid": "PMID",
                    "title": "Article title",
                    "abstract": st.column_config.TextColumn(
                        "Abstract",
                        width="large",
                    ),
                    "journal": "Journal",
                    "publication_year": "Year",
                },
            )

            d1, d2 = st.columns(2)

            with d1:
                st.download_button(
                    "↓  Download research CSV",
                    data=results.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="generalmedicoai_research.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with d2:
                if st.button(
                    "＋  Index articles into ChromaDB",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner(
                        "Preparing and indexing article chunks..."
                    ):
                        try:
                            prepared = engine.prepare_article_text(
                                results
                            )

                            chunks = engine.chunk_articles(
                                prepared
                            )

                            indexed = engine.index_chunks(
                                chunks
                            )

                            st.success(
                                f"Successfully indexed {indexed} chunks."
                            )

                        except Exception as exc:
                            st.error(
                                f"Indexing failed: {exc}"
                            )


# ============================================================
# 10. EVIDENCE EXPLORER
# ============================================================

elif page == "Evidence Explorer":

    show_hero(
        "TRANSPARENT AI RESEARCH",
        "Evidence Explorer",
        "Explore retrieved research passages, inspect their metadata "
        "and trace the evidence to its original publication.",
    )

    result = st.session_state.last_result

    if not result:

        st.markdown(
            """
            <div class="welcome-card">
                <div class="welcome-title">
                    Your evidence workspace is ready.
                </div>
                <div class="welcome-text">
                    Submit a question in the AI Medical Assistant
                    to populate this page with retrieved evidence.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        section_heading(
            "CURRENT RESEARCH",
            "Evidence retrieval report",
        )

        st.markdown(
            f"""
            <div class="surface">
                <div class="eyebrow">RESEARCH QUESTION</div>
                <div class="surface-heading">
                    {safe_text(result.get("question", ""))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        evidence = result.get("retrieved", [])

        if evidence:

            source_count = len({
                str(
                    item.get(
                        "pmid",
                        item.get("document_id", "")
                    )
                )
                for item in evidence
            })

            similarities = []

            for item in evidence:
                try:
                    similarities.append(
                        float(item.get("similarity", 0))
                    )
                except (TypeError, ValueError):
                    pass

            average = (
                sum(similarities) / len(similarities)
                if similarities else None
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                add_metric(
                    "Retrieved passages",
                    len(evidence),
                    "Evidence chunks",
                )

            with c2:
                add_metric(
                    "Unique publications",
                    source_count,
                    "Distinct evidence sources",
                )

            with c3:
                add_metric(
                    "Mean similarity",
                    f"{average:.3f}" if average is not None else "N/A",
                    "Retrieval indicator only",
                )

            section_heading(
                "SOURCE INSPECTION",
                "Retrieved research passages",
            )

            render_sources(evidence)

        else:
            st.warning(
                "No relevant evidence was retrieved for this answer."
            )


# ============================================================
# 11. MEDICAL PDF INTELLIGENCE
# ============================================================

elif page == "Medical PDF Intelligence":

    show_hero(
        "MEDICAL DOCUMENT INTELLIGENCE",
        "Medical PDF Intelligence",
        "Upload medical research papers, index their page-level "
        "content and ask evidence-grounded questions across your documents.",
    )

    try:
        pdf_documents = engine.list_medical_pdfs()
    except Exception as exc:
        pdf_documents = []
        st.error(f"Unable to access the PDF collection: {exc}")

    pdf_chunks = sum(
        item.get("chunks", 0)
        for item in pdf_documents
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        add_metric(
            "Uploaded documents",
            len(pdf_documents),
            "Unique PDF files",
        )

    with c2:
        add_metric(
            "Indexed PDF chunks",
            pdf_chunks,
            "Page-aware evidence chunks",
        )

    with c3:
        add_metric(
            "PDF collection",
            "Connected",
            engine.PDF_COLLECTION_NAME,
        )

    upload_tab, question_tab, library_tab = st.tabs([
        "Upload & Index",
        "Ask Your PDFs",
        "Document Library",
    ])

    # --------------------------------------------------------
    # UPLOAD AND INDEX
    # --------------------------------------------------------

    with upload_tab:

        section_heading(
            "DOCUMENT INGESTION",
            "Upload medical research papers",
            "Upload PDF files to extract page-level text and "
            "store their embeddings in the separate PDF collection.",
        )

        uploaded_files = st.file_uploader(
            "Choose medical research PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Maximum file size: 25 MB per PDF. Maximum 500 pages.",
            key="medical_pdf_uploader",
        )

        if uploaded_files:

            st.write(
                f"Selected documents: {len(uploaded_files)}"
            )

            for file in uploaded_files:
                st.caption(
                    f"• {file.name} · "
                    f"{file.size / (1024 * 1024):.2f} MB"
                )

            if st.button(
                "＋  Extract and index selected PDFs",
                type="primary",
                use_container_width=True,
            ):

                progress = st.progress(0)
                results = []

                for index, file in enumerate(uploaded_files):

                    try:
                        with st.spinner(
                            f"Processing {file.name}..."
                        ):
                            result = engine.ingest_medical_pdf(
                                pdf_file=file,
                                filename=file.name,
                            )

                            results.append(result)

                    except Exception as exc:
                        results.append({
                            "status": "error",
                            "filename": file.name,
                            "message": str(exc),
                        })

                    progress.progress(
                        (index + 1) / len(uploaded_files)
                    )

                st.session_state["pdf_upload_results"] = results

                st.rerun()

        for result in st.session_state.get(
            "pdf_upload_results", []
        ):

            if result.get("status") in (
                "success",
                "already_indexed",
            ):
                st.success(
                    f"{result.get('filename')}: "
                    f"{result.get('message', result.get('status'))}"
                )
            else:
                st.error(
                    f"{result.get('filename', 'PDF')}: "
                    f"{result.get('message', 'Indexing failed')}"
                )

        st.markdown(
            """
            <div class="disclaimer">
                <b>PDF extraction limitation:</b>
                This module extracts selectable text from PDFs.
                Scanned image-only PDFs require OCR, which is not
                currently implemented. A successful upload does
                not guarantee that every page contains extractable text.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------
    # PDF QUESTION ANSWERING
    # --------------------------------------------------------

    with question_tab:

        section_heading(
            "DOCUMENT QUESTION ANSWERING",
            "Ask questions across your medical PDFs",
            "Answers use retrieved document passages and include "
            "document names and page references.",
        )

        if not pdf_documents:

            st.info(
                "Upload and index at least one medical PDF to use this workspace."
            )

        else:

            document_options = {
                item["filename"]: item["document_id"]
                for item in pdf_documents
            }

            selected_names = st.multiselect(
                "Choose documents",
                options=list(document_options.keys()),
                default=list(document_options.keys()),
                key="pdf_question_documents",
            )

            pdf_question = st.text_area(
                "Your research question",
                placeholder=(
                    "Example: What conclusions do these papers "
                    "report about cardiovascular risk?"
                ),
                height=100,
                key="pdf_research_question",
            )

            top_k = st.slider(
                "Number of evidence passages",
                min_value=2,
                max_value=15,
                value=8,
                key="pdf_question_top_k",
            )

            if st.button(
                "⌕  Ask Medical PDFs",
                type="primary",
                use_container_width=True,
            ):

                if not pdf_question.strip():
                    st.warning(
                        "Please enter a research question."
                    )

                elif not selected_names:
                    st.warning(
                        "Select at least one PDF document."
                    )

                else:
                    selected_ids = [
                        document_options[name]
                        for name in selected_names
                    ]

                    with st.spinner(
                        "Retrieving evidence from your PDFs..."
                    ):

                        result = engine.ask_medical_pdfs(
                            question=pdf_question,
                            top_k=top_k,
                            document_ids=selected_ids,
                        )

                        st.session_state.pdf_qa_result = result

            pdf_result = st.session_state.pdf_qa_result

            if pdf_result:

                section_heading(
                    "PDF RESEARCH RESPONSE",
                    "Generated answer",
                )

                st.markdown(
                    pdf_result.get(
                        "answer",
                        "No answer was generated.",
                    )
                )

                st.caption(
                    f"Status: {pdf_result.get('status', 'unknown')} "
                    f"· Provider: {pdf_result.get('provider', 'Unavailable')}"
                )

                pdf_sources = pdf_result.get(
                    "sources",
                    [],
                )

                if pdf_sources:
                    with st.expander(
                        f"View supporting PDF evidence · {len(pdf_sources)} passages",
                        expanded=True,
                    ):
                        render_sources(pdf_sources)

    # --------------------------------------------------------
    # PDF LIBRARY
    # --------------------------------------------------------

    with library_tab:

        section_heading(
            "DOCUMENT MANAGEMENT",
            "Your indexed medical documents",
            "Review document metadata and remove documents from "
            "the persistent PDF vector collection.",
        )

        try:
            current_documents = engine.list_medical_pdfs()
        except Exception as exc:
            current_documents = []
            st.error(str(exc))

        if not current_documents:

            st.info(
                "No medical PDF documents have been indexed yet."
            )

        else:

            library_frame = pd.DataFrame([
                {
                    "Document": item.get("filename"),
                    "Indexed chunks": item.get("chunks"),
                    "Document ID": item.get("document_id"),
                    "Uploaded at": item.get("uploaded_at"),
                }
                for item in current_documents
            ])

            st.dataframe(
                library_frame,
                use_container_width=True,
                hide_index=True,
            )

            delete_options = {
                item["filename"]: item["document_id"]
                for item in current_documents
            }

            selected_delete = st.selectbox(
                "Select a document to delete",
                options=list(delete_options.keys()),
                key="pdf_delete_selection",
            )

            confirm_delete = st.checkbox(
                "I understand that deleting this document removes its indexed chunks.",
                key="confirm_pdf_delete",
            )

            if st.button(
                "Delete selected document",
                type="primary",
                use_container_width=True,
            ):

                if not confirm_delete:
                    st.warning(
                        "Please confirm the deletion first."
                    )

                else:
                    try:
                        deleted = engine.delete_medical_pdf(
                            delete_options[selected_delete]
                        )

                        if deleted.get("status") == "success":
                            st.success(
                                f"Deleted {deleted.get('deleted_chunks', 0)} indexed chunks."
                            )
                            st.rerun()
                        else:
                            st.warning(
                                "The selected document was not found."
                            )

                    except Exception as exc:
                        st.error(
                            f"Document deletion failed: {exc}"
                        )


# ============================================================
# 12. CLINICAL EVIDENCE COMPARISON
# ============================================================

elif page == "Clinical Evidence Comparison":

    show_hero(
        "CROSS-SOURCE CLINICAL ANALYSIS",
        "Clinical Evidence Comparison",
        "Compare findings from PubMed publications and uploaded "
        "medical PDFs. Identify agreement, conflicting findings, "
        "methodological differences and evidence limitations.",
    )

    try:
        available_pdfs = engine.list_medical_pdfs()
    except Exception:
        available_pdfs = []

    section_heading(
        "COMPARISON WORKSPACE",
        "Configure your evidence comparison",
        "The comparison uses retrieved evidence from the sources "
        "you select. It does not establish clinical consensus.",
    )

    comparison_question = st.text_area(
        "Research question",
        placeholder=(
            "Example: Do the available studies agree on the "
            "relationship between hypertension and cardiovascular risk?"
        ),
        height=100,
        key="comparison_question",
    )

    include_pubmed = st.checkbox(
        "Include PubMed research evidence",
        value=True,
        key="comparison_include_pubmed",
    )

    pdf_options = {
        item["filename"]: item["document_id"]
        for item in available_pdfs
    }

    selected_pdf_names = st.multiselect(
        "Select PDF documents to include",
        options=list(pdf_options.keys()),
        default=list(pdf_options.keys()),
        key="comparison_pdf_selection",
    )

    comparison_top_k = st.slider(
        "Maximum combined evidence passages",
        min_value=2,
        max_value=16,
        value=8,
        key="comparison_top_k",
    )

    st.markdown(
        """
        <div class="disclaimer">
            <b>Comparison requirement:</b>
            At least two evidence passages are needed for a
            meaningful comparison. The system may identify
            differences in findings, but those differences do not
            automatically mean that one study is incorrect.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "⇄  Retrieve and compare clinical evidence",
        type="primary",
        use_container_width=True,
    ):

        if len(comparison_question.strip()) < 5:

            st.warning(
                "Please enter a complete research question."
            )

        elif not include_pubmed and not selected_pdf_names:

            st.warning(
                "Enable PubMed or select at least one PDF source."
            )

        else:

            selected_pdf_ids = [
                pdf_options[name]
                for name in selected_pdf_names
            ]

            allowed_pmids = (
                None
                if include_pubmed
                else []
            )

            with st.spinner(
                "Retrieving and comparing research evidence..."
            ):

                try:

                    comparison_result = engine.compare_research_sources(
                        question=comparison_question,
                        document_ids=selected_pdf_ids,
                        top_k=comparison_top_k,
                        allowed_pmids=allowed_pmids,
                    )

                    st.session_state.comparison_result = (
                        comparison_result
                    )

                except Exception as exc:

                    st.session_state.comparison_result = {
                        "status": "error",
                        "question": comparison_question,
                        "comparison": str(exc),
                        "sources": [],
                        "retrieved": [],
                    }

    comparison_result = st.session_state.comparison_result

    if comparison_result:

        section_heading(
            "COMPARISON RESULTS",
            "Clinical evidence analysis",
        )

        status = comparison_result.get(
            "status",
            "unknown",
        )

        if status == "success":
            st.success(
                "Evidence comparison generated successfully."
            )
        elif status == "insufficient_sources":
            st.warning(
                "At least two retrieved sources are needed."
            )
        else:
            st.warning(
                f"Comparison status: {status}"
            )

        st.markdown(
            comparison_result.get(
                "comparison",
                "No comparison was generated.",
            )
        )

        comparison_sources = comparison_result.get(
            "sources",
            comparison_result.get("retrieved", []),
        )

        if comparison_sources:

            section_heading(
                "SOURCE TRANSPARENCY",
                "Evidence included in the comparison",
            )

            source_types = [
                item.get("source_type", "pubmed")
                for item in comparison_sources
            ]

            pubmed_count = source_types.count("pubmed")
            pdf_count = source_types.count("medical_pdf")

            a, b, c = st.columns(3)

            with a:
                add_metric(
                    "Total passages",
                    len(comparison_sources),
                    "Retrieved evidence",
                )

            with b:
                add_metric(
                    "PubMed passages",
                    pubmed_count,
                    "Scientific literature",
                )

            with c:
                add_metric(
                    "PDF passages",
                    pdf_count,
                    "Uploaded research papers",
                )

            render_sources(comparison_sources)


# ============================================================
# 13. RAG ANALYTICS
# ============================================================

elif page == "RAG Analytics":

    show_hero(
        "RETRIEVAL PERFORMANCE",
        "RAG Analytics",
        "Explore research activity, retrieval statistics and "
        "knowledge-base information from the current session.",
    )

    history = st.session_state.research_history

    successful = sum(
        1
        for item in history
        if item["status"] == "success"
    )

    total_references = sum(
        item["sources"]
        for item in history
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        add_metric(
            "Questions",
            len(history),
            "Session research activity",
        )

    with c2:
        add_metric(
            "Successful answers",
            successful,
            "Completed generations",
        )

    with c3:
        add_metric(
            "Source references",
            total_references,
            "Unique articles per question",
        )

    if history:

        frame = pd.DataFrame(history)

        section_heading(
            "ACTIVITY MONITOR",
            "Research performance overview",
        )

        chart = px.bar(
            frame,
            x="timestamp",
            y="sources",
            color="status",
            hover_data=["question", "provider"],
            title="Unique sources retrieved per question",
            template="plotly_white",
            color_discrete_map={
                "success": "#087e76",
                "error": "#b94a55",
            },
        )

        chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_family="serif",
            font_color="#123b38",
            title_font_size=16,
            margin=dict(
                l=10,
                r=10,
                t=55,
                b=10,
            ),
            xaxis_title="Research timestamp",
            yaxis_title="Unique sources",
            legend_title="Response status",
        )

        # Keep our own dark text colour on the light page
        chart.update_layout(title_font_color="#123b38")
        chart.update_xaxes(color="#123b38")
        chart.update_yaxes(color="#123b38")
        chart.update_layout(legend_font_color="#123b38")

        st.plotly_chart(
            chart,
            use_container_width=True,
            theme=None,
        )

        section_heading(
            "SESSION LOG",
            "Research history",
        )

        st.dataframe(
            frame,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Your analytics dashboard will populate after "
            "you submit your first research question."
        )

    section_heading(
        "KNOWLEDGE BASE",
        "Vector database statistics",
    )

    try:

        pubmed_collection = engine.get_chroma_collection()
        pdf_collection = engine.get_pdf_collection()

        kb1, kb2, kb3 = st.columns(3)

        with kb1:
            add_metric(
                "PubMed chunks",
                pubmed_collection.count(),
                "pubmed_research",
            )

        with kb2:
            add_metric(
                "PDF chunks",
                pdf_collection.count(),
                "medical_pdf_research",
            )

        with kb3:
            add_metric(
                "Total indexed chunks",
                (
                    pubmed_collection.count()
                    + pdf_collection.count()
                ),
                "Both collections",
            )

    except Exception as exc:
        st.warning(
            f"Knowledge-base statistics unavailable: {exc}"
        )


# ============================================================
# 14. EVALUATION CENTER
# ============================================================

elif page == "Evaluation Center":

    show_hero(
        "QUALITY ASSURANCE",
        "Evaluation Center",
        "Inspect basic retrieval statistics and citation-integrity "
        "diagnostics for your latest generated research response.",
    )

    evaluation = st.session_state.last_evaluation

    if not evaluation:

        st.markdown(
            """
            <div class="welcome-card">
                <div class="welcome-title">
                    Evaluation report awaiting data.
                </div>
                <div class="welcome-text">
                    Submit a medical research question to generate
                    retrieval and citation diagnostics.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        section_heading(
            "RETRIEVAL DIAGNOSTICS",
            "Research quality indicators",
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            add_metric(
                "Evidence chunks",
                evaluation.get("evidence_chunks", 0),
                "Retrieved passages",
            )

        with c2:
            add_metric(
                "Distinct sources",
                evaluation.get("distinct_sources", 0),
                "Unique PubMed articles",
            )

        with c3:
            score = evaluation.get("mean_similarity")

            add_metric(
                "Mean similarity",
                f"{score:.3f}" if score is not None else "N/A",
                "Retrieval relevance indicator",
            )

        section_heading(
            "CITATION VALIDATION",
            "Citation integrity check",
        )

        if evaluation.get("citation_integrity"):
            st.success(
                "Every detected PMID citation belongs to "
                "the retrieved source set."
            )
        else:
            st.warning(
                "The citation-integrity check did not pass. "
                "Review the answer and retrieved source set."
            )

        st.markdown(
            """
            <div class="disclaimer">
                <b>Evaluation limitation:</b>
                Citation integrity is a heuristic check.
                It does not verify that each medical claim is
                factually supported by the cited publication.
                Retrieval similarity is not clinical accuracy.
            </div>
            """,
            unsafe_allow_html=True,
        )

        section_heading(
            "EVALUATION DETAILS",
            "Diagnostic report",
        )

        st.json(evaluation)

        result = st.session_state.last_result

        if result:

            section_heading(
                "GENERATED OUTPUT",
                "Latest research answer",
            )

            st.markdown(
                result.get("answer", "")
            )


# ============================================================
# 15. ADVANCED RAG QUALITY MONITOR
# ============================================================

elif page == "Advanced RAG Quality Monitor":

    show_hero(
        "ADVANCED RAG EVALUATION",
        "RAG Quality & Evaluation Monitor",
        "Evaluate retrieval performance, citation coverage, "
        "answer quality and evidence alignment using labelled "
        "retrieval metrics and optional model-based assessment.",
    )

    result = st.session_state.last_result

    if not result:

        st.markdown(
            """
            <div class="welcome-card">
                <div class="welcome-title">
                    Your evaluation workspace is ready.
                </div>
                <div class="welcome-text">
                    Generate a research response first using the
                    AI Medical Assistant. The evaluation monitor
                    will then analyse its retrieved evidence.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        evidence = result.get("retrieved", [])

        section_heading(
            "EVALUATION INPUT",
            "Latest RAG response",
        )

        st.markdown(
            f"""
            <div class="surface">
                <div class="eyebrow">RESEARCH QUESTION</div>
                <div class="surface-heading">
                    {safe_text(result.get("question", ""))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(
            f"Response status: **{result.get('status', 'unknown')}**"
        )

        st.write(
            f"Retrieved evidence passages: **{len(evidence)}**"
        )

        st.markdown(
            "**Retrieved source identifiers**"
        )

        source_ids = []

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
                source_ids.append(source_id)

        if source_ids:
            st.code(
                "\n".join(source_ids),
                language="text",
            )
        else:
            st.info(
                "No source identifiers are available."
            )

        section_heading(
            "LABELLED RETRIEVAL EVALUATION",
            "Precision, Recall and F1",
            "Enter known relevant source identifiers to calculate "
            "label-based retrieval metrics. Use PMID values for "
            "PubMed sources or the full document_id:page:chunk "
            "identifier for PDF evidence.",
        )

        relevant_ids_text = st.text_area(
            "Relevant source IDs (comma-separated)",
            placeholder=(
                "Example: 12345678, 23456789\n"
                "For a PDF: document_id:3:0"
            ),
            height=90,
            key="relevant_source_ids",
        )

        run_model = st.checkbox(
            "Run model-based answer quality assessment",
            value=False,
            key="run_model_evaluation",
            help=(
                "Uses the configured LLM to assess relevance, "
                "evidence alignment, completeness, uncertainty "
                "handling and medical safety."
            ),
        )

        if st.button(
            "◎  Run Advanced RAG Evaluation",
            type="primary",
            use_container_width=True,
        ):

            relevant_ids = [
                value.strip()
                for value in relevant_ids_text.replace("\n", ",").split(",")
                if value.strip()
            ]

            with st.spinner(
                "Running advanced RAG evaluation..."
            ):

                try:

                    advanced = engine.evaluate_rag_advanced(
                        result=result,
                        relevant_source_ids=(
                            relevant_ids
                            if relevant_ids
                            else None
                        ),
                        run_model_evaluation=run_model,
                    )

                    st.session_state.advanced_evaluation = advanced

                except Exception as exc:

                    st.session_state.advanced_evaluation = {
                        "status": "error",
                        "message": str(exc),
                    }

        advanced = st.session_state.advanced_evaluation

        if advanced:

            section_heading(
                "RETRIEVAL QUALITY",
                "Retrieval performance diagnostics",
            )

            basic = advanced.get(
                "basic_diagnostics",
                {},
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                add_metric(
                    "Retrieved chunks",
                    basic.get("retrieved_chunks", 0),
                    "Evidence passages",
                )

            with c2:
                add_metric(
                    "Distinct sources",
                    basic.get("distinct_sources", 0),
                    "Unique source documents",
                )

            with c3:
                similarity = basic.get("mean_similarity")

                add_metric(
                    "Mean similarity",
                    (
                        f"{similarity:.3f}"
                        if similarity is not None
                        else "N/A"
                    ),
                    "Retrieval relevance only",
                )

            retrieval = advanced.get(
                "retrieval_metrics",
                {},
            )

            section_heading(
                "LABEL-BASED METRICS",
                "Precision, Recall and F1",
            )

            if retrieval.get("evaluation_available"):

                m1, m2, m3 = st.columns(3)

                with m1:
                    add_metric(
                        "Precision",
                        f"{retrieval['precision']:.3f}",
                        "Relevant retrieved / retrieved",
                    )

                with m2:
                    add_metric(
                        "Recall",
                        f"{retrieval['recall']:.3f}",
                        "Relevant retrieved / all relevant",
                    )

                with m3:
                    add_metric(
                        "F1 score",
                        f"{retrieval['f1']:.3f}",
                        "Harmonic mean of precision and recall",
                    )

                st.json(
                    advanced.get("metrics_at_k", {})
                )

            else:

                st.info(
                    retrieval.get(
                        "reason",
                        "Labelled relevant source IDs are required."
                    )
                )

            section_heading(
                "CITATION QUALITY",
                "Citation coverage and integrity",
            )

            citation = advanced.get(
                "citation_metrics",
                {},
            )

            a, b, c = st.columns(3)

            with a:
                add_metric(
                    "Citation integrity",
                    (
                        "PASS"
                        if citation.get("citation_integrity")
                        else "REVIEW"
                    ),
                    "Identifiers match retrieved sources",
                )

            with b:
                add_metric(
                    "Total citations",
                    citation.get("citation_count", 0),
                    "Detected citation identifiers",
                )

            with c:
                coverage = citation.get("citation_coverage")

                add_metric(
                    "Citation coverage",
                    (
                        f"{coverage * 100:.1f}%"
                        if coverage is not None
                        else "N/A"
                    ),
                    "Valid identifiers / detected identifiers",
                )

            if citation.get("citation_integrity"):
                st.success(
                    "Detected citation identifiers match the retrieved source set."
                )
            else:
                st.warning(
                    "One or more citation identifiers did not match "
                    "the retrieved source set, or no valid source "
                    "citation was detected."
                )

            section_heading(
                "MODEL-BASED QUALITY REVIEW",
                "Automated answer assessment",
            )

            model_result = advanced.get(
                "model_assessment"
            )

            if model_result is None:

                st.info(
                    "Model-based assessment was not requested. "
                    "Enable the option above to run it."
                )

            elif model_result.get("status") == "success":

                assessment = model_result.get(
                    "assessment",
                    {},
                )

                score_names = [
                    ("Relevance", "relevance_score"),
                    ("Evidence alignment", "evidence_alignment_score"),
                    ("Completeness", "completeness_score"),
                    ("Uncertainty handling", "uncertainty_score"),
                    ("Medical safety", "medical_safety_score"),
                    ("Overall score", "overall_score"),
                ]

                score_columns = st.columns(3)

                for index, (label, key) in enumerate(score_names):

                    with score_columns[index % 3]:
                        score = assessment.get(key, 0)

                        add_metric(
                            label,
                            f"{score}/5",
                            "Automated model assessment",
                        )

                for label, key in [
                    ("Supported observations", "supported_observations"),
                    ("Unsupported or uncertain claims", "unsupported_or_uncertain_claims"),
                    ("Improvement suggestions", "improvement_suggestions"),
                ]:

                    section_heading(
                        "MODEL REVIEW",
                        label,
                    )

                    items = assessment.get(key, [])

                    if items:
                        for item in items:
                            st.markdown(f"- {item}")
                    else:
                        st.caption("No items returned.")

                st.caption(
                    model_result.get("limitations", "")
                )

            else:

                st.warning(
                    model_result.get(
                        "message",
                        "Model-based assessment was unavailable."
                    )
                )

            section_heading(
                "FULL EVALUATION REPORT",
                "Diagnostic JSON",
            )

            st.json(advanced)

            st.download_button(
                "↓  Download evaluation report",
                data=pd.Series(advanced).to_json(
                    indent=2,
                    force_ascii=False,
                ),
                file_name="generalmedicoai_rag_evaluation.json",
                mime="application/json",
                use_container_width=True,
            )

            st.markdown(
                """
                <div class="disclaimer">
                    <b>Important evaluation limitations:</b>
                    Precision, Recall and F1 depend on labelled
                    relevant source IDs. Citation integrity checks
                    identifiers, not claim-level factual support.
                    Model-based scores are automated estimates,
                    not medical expert verification or proof of
                    clinical accuracy.
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================
# 16. SYSTEM HEALTH
# ============================================================

elif page == "System Health":

    show_hero(
        "PLATFORM CONFIGURATION",
        "System Health",
        "Inspect the configured language model, embedding model "
        "and both persistent vector databases.",
    )

    if st.button(
        "↻  Refresh system information",
        type="primary",
    ):
        st.rerun()

    try:

        status = engine.get_extended_system_status()

        section_heading(
            "INFRASTRUCTURE",
            "Core system components",
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            add_metric(
                "PubMed database",
                status.get("database_status", "Unknown"),
                "pubmed_research",
            )

        with c2:
            add_metric(
                "PubMed chunks",
                status.get("indexed_chunks", 0),
                "Persistent knowledge base",
            )

        with c3:
            add_metric(
                "Embedding model",
                "Configured",
                status.get("embedding_model", "Unknown"),
            )

        section_heading(
            "PDF INTELLIGENCE",
            "Medical document database",
        )

        p1, p2, p3 = st.columns(3)

        with p1:
            add_metric(
                "PDF database",
                status.get("pdf_database_status", "Unknown"),
                status.get("pdf_collection", "Unknown"),
            )

        with p2:
            add_metric(
                "PDF indexed chunks",
                status.get("pdf_indexed_chunks", 0),
                "Page-aware vector chunks",
            )

        with p3:
            add_metric(
                "Uploaded documents",
                status.get("uploaded_pdf_documents", 0),
                "Unique PDF documents",
            )

        section_heading(
            "AI CONFIGURATION",
            "Model and provider settings",
        )

        config = pd.DataFrame([
            {
                "Component": "Groq API",
                "Configuration": (
                    "Configured"
                    if status.get("groq_configured")
                    else "API key missing"
                ),
            },
            {
                "Component": "Groq model",
                "Configuration": status.get(
                    "groq_model",
                    "Unknown",
                ),
            },
            {
                "Component": "Ollama model",
                "Configuration": status.get(
                    "ollama_model",
                    "Unknown",
                ),
            },
            {
                "Component": "Embedding model",
                "Configuration": status.get(
                    "embedding_model",
                    "Unknown",
                ),
            },
            {
                "Component": "PubMed collection",
                "Configuration": status.get(
                    "pubmed_collection",
                    "Unknown",
                ),
            },
            {
                "Component": "PDF collection",
                "Configuration": status.get(
                    "pdf_collection",
                    "Unknown",
                ),
            },
            {
                "Component": "Database location",
                "Configuration": str(
                    PROJECT_DIR / "data" / "chroma_db"
                ),
            },
        ])

        st.dataframe(
            config,
            use_container_width=True,
            hide_index=True,
        )

        section_heading(
            "PROVIDER CONFIGURATION",
            "AI provider readiness",
        )

        if status.get("groq_configured"):
            st.success(
                "Groq API credentials are configured."
            )
        else:
            st.warning(
                "Groq API credentials are not configured."
            )

        st.info(
            "A configured API key does not confirm that the "
            "provider is reachable. Provider availability is "
            "confirmed only when a request is executed."
        )

        st.caption(
            "Ollama must be installed, running and have the "
            "configured model available for local inference."
        )

        st.caption(
            f"Project directory: {status.get('project_directory', PROJECT_DIR)}"
        )

    except Exception as exc:

        st.error(
            f"Unable to retrieve system status: {exc}"
        )


# ============================================================
# 17. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <b style="color:#004743;">GENERALMEDICOAI</b><br>
        CLINICAL RESEARCH INTELLIGENCE PLATFORM<br>
        PUBMED · MEDICAL PDF INTELLIGENCE · EVIDENCE COMPARISON<br>
        CHROMADB · SEMANTIC RETRIEVAL · ADVANCED RAG EVALUATION<br><br>
        RESEARCH INFORMATION ONLY · NOT A MEDICAL DIAGNOSIS
    </div>
    """,
    unsafe_allow_html=True,
)
from ui_theme import apply_theme
apply_theme()
