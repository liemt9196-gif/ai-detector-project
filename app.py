"""Streamlit Demo placeholder (owned by TV1).

Will load preprocessors + 4 best trained models (.joblib) from src.config
to analyze uploaded .docx / .pdf academic reports.
"""

import streamlit as st

st.set_page_config(page_title="AI Content Screening (Text + Image)", layout="wide")
st.title("Hệ thống sàng lọc nội dung AI trong báo cáo học thuật")
st.info("Khung khởi tạo — TV1 sẽ hoàn thiện ở Chặng 4 sau khi có 4 file best_task*.joblib.")
