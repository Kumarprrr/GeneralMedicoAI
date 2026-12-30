import streamlit as st

CSS = """
<style>
html {font-size: 17px !important;}
.stApp {filter: grayscale(100%);}
[data-testid="stAppViewContainer"], [data-testid="stHeader"] {background: #FFFFFF !important;}
[data-testid="stSidebar"] {background: #000000 !important;}
[data-testid="stSidebar"] :is(h1,h2,h3,h4,p,label,li,span,small) {color: #FFFFFF !important;}
[data-testid="stMain"] :is(h1,h2,h3,h4) {color: #000000;}
:is(.stButton,.stDownloadButton,.stFormSubmitButton) button {
  background: #000000 !important; border: 1px solid #000000 !important; border-radius: 8px !important;}
:is(.stButton,.stDownloadButton,.stFormSubmitButton) button :is(p,span,div) {color: #FFFFFF !important;}
:is(.stButton,.stDownloadButton,.stFormSubmitButton) button:hover {background: #333333 !important;}
[data-testid="stSidebar"] .stButton button {border-color: #FFFFFF !important;}
[data-testid="stMetric"], [data-testid="stExpander"] {
  background: #FFFFFF !important; border: 1px solid #BFBFBF; border-radius: 10px;}
[data-testid="stMetric"] {padding: 14px 18px;}
[data-testid="stExpander"] summary {background: #F2F2F2 !important;}
[data-testid="stExpander"] summary :is(p,span) {color: #000000 !important;}
[data-testid="stAlertContainer"] {background: #F2F2F2 !important; border: 1px solid #000000;}
[data-testid="stAlertContainer"] :is(p,span,div) {color: #000000 !important;}
.stTextInput input, .stNumberInput input, .stTextArea textarea {
  background: #FFFFFF !important; color: #000000 !important;}
[data-testid="stFileUploaderDropzone"] {background: #FFFFFF !important; border: 2px dashed #000000;}
</style>
"""

def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)
