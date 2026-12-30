import os
import runpy
import sys
from pathlib import Path

import streamlit as st

# Streamlit Cloud: use a newer SQLite for ChromaDB (skipped on Windows)
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

root = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(root / "Backend"), str(root / "Frontend")]

try:
    for key, value in st.secrets.items():
        os.environ[key] = str(value)
except Exception:
    pass  # no secrets file on your computer; .env is used

import engine

sys.modules["api_client"] = engine
runpy.run_path(str(root / "Frontend" / "app.py"), run_name="__main__")
