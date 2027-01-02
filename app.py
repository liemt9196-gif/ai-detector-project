import hashlib
import html
import io
import re
import time
from urllib.parse import quote

import joblib
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
import streamlit as st
import torch
import torch.nn as nn
from docx import Document
from PIL import Image
from torchvision import models

from src import config
from src.text_utils import (
    TEXT_STAT_NAMES,
    VI_AI_CONNECTORS,
    _PUNCT_PATTERN,
    _WORD_PATTERN,
    extract_text_stats,
    normalize_text,
    score_sentence_suspicion,
    split_sentences_vi,
)

matplotlib.use("Agg")

# ==============================================================================
# Cau hinh trang & he thong mau sac GitHub Light Mode
# ==============================================================================
st.set_page_config(
    page_title="Kiểm tra nội dung AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _svg_uri(svg_markup):
    return "data:image/svg+xml," + quote(svg_markup.strip(), safe="")


# Icon SVG hien dai dung chung cho Header, Nut bam va Dropzone (khong dung emoji tho)
URI_TAB_CHECK = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>"
    "<rect x='3' y='2.5' width='13' height='17' rx='2.5' fill='#E0F2FE' stroke='#0EA5E9' stroke-width='1.6'/>"
    "<line x1='6.5' y1='7' x2='12.5' y2='7' stroke='#38BDF8' stroke-width='1.6' stroke-linecap='round'/>"
    "<line x1='6.5' y1='10.5' x2='11.5' y2='10.5' stroke='#38BDF8' stroke-width='1.6' stroke-linecap='round'/>"
    "<line x1='6.5' y1='14' x2='9.5' y2='14' stroke='#38BDF8' stroke-width='1.6' stroke-linecap='round'/>"
    "<circle cx='15.8' cy='15.5' r='4.2' fill='#FFFFFF' stroke='#2563EB' stroke-width='1.8'/>"
    "<path d='M18.9 18.6L21.5 21.2' stroke='#2563EB' stroke-width='2' stroke-linecap='round'/>"
    "</svg>"
)
URI_TAB_NET = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>"
    "<path d='M6 12L12 5.5M6 12L12 18.5M12 5.5L18.5 8.5M12 18.5L18.5 15.5M12 5.5L18.5 15.5M12 18.5L18.5 8.5' stroke='#94A3B8' stroke-width='1.4'/>"
    "<circle cx='5.5' cy='12' r='2.4' fill='#38BDF8' stroke='#0284C7' stroke-width='1.3'/>"
    "<circle cx='12' cy='5.5' r='2.3' fill='#818CF8' stroke='#4F46E5' stroke-width='1.3'/>"
    "<circle cx='12' cy='18.5' r='2.3' fill='#60A5FA' stroke='#2563EB' stroke-width='1.3'/>"
    "<circle cx='18.5' cy='8.5' r='2.2' fill='#C084FC' stroke='#9333EA' stroke-width='1.3'/>"
    "<circle cx='18.5' cy='15.5' r='2.2' fill='#34D399' stroke='#059669' stroke-width='1.3'/>"
    "</svg>"
)
URI_KEYBOARD = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>"
    "<rect x='2.5' y='5.5' width='19' height='13' rx='2.5' fill='#EFF6FF' stroke='#2563EB' stroke-width='1.7'/>"
    "<path d='M6.5 9.5H8M10.5 9.5H12M14.5 9.5H16M17.5 9.5H18M6.5 12.5H8.5M11 12.5H13M15.5 12.5H17.5M8.5 15.5H15.5' stroke='#2563EB' stroke-width='1.7' stroke-linecap='round'/>"
    "</svg>"
)
URI_FOLDER = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>"
    "<path d='M3 7.2C3 5.98 3.98 5 5.2 5H9.6L11.5 7.2H18.8C20.02 7.2 21 8.18 21 9.4V17.3C21 18.52 20.02 19.5 18.8 19.5H5.2C3.98 19.5 3 18.52 3 17.3V7.2Z' fill='#FEF3C7' stroke='#D97706' stroke-width='1.6' stroke-linejoin='round'/>"
    "<path d='M12 15.5V10.8M12 10.8L9.8 13M12 10.8L14.2 13' stroke='#B45309' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)
URI_ANALYZE = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'>"
    "<circle cx='10.5' cy='10.5' r='6.2' stroke='#FFFFFF' stroke-width='2'/>"
    "<path d='M15.2 15.2L20 20' stroke='#FFFFFF' stroke-width='2.2' stroke-linecap='round'/>"
    "<path d='M10.5 7.6V13.4M7.6 10.5H13.4' stroke='#BFDBFE' stroke-width='1.6' stroke-linecap='round'/>"
    "</svg>"
)
URI_CLOUD_UP = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48' fill='none'>"
    "<path d='M14.5 36.5H34.5C39.2 36.5 43 32.8 43 28.2C43 23.9 39.7 20.4 35.4 20C34.2 13.7 28.7 9 22 9C14.7 9 8.8 14.8 8.5 22C5.4 23.1 3.2 26 3.2 29.5C3.2 33.4 6.4 36.5 10.5 36.5H14.5Z' fill='#E0F2FE' stroke='#0EA5E9' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/>"
    "<path d='M24 37.5V22.5M24 22.5L18.5 28M24 22.5L29.5 28' stroke='#1D4ED8' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)

SVG_DOC_TITLE = (
    "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' style='flex-shrink:0;'>"
    "<path d='M6.5 3.5H14L18.5 8V19.5C18.5 20.33 17.83 21 17 21H6.5C5.67 21 5 20.33 5 19.5V5C5 4.17 5.67 3.5 6.5 3.5Z' fill='#F1F5F9' stroke='#64748B' stroke-width='1.7' stroke-linejoin='round'/>"
    "<path d='M14 3.5V8H18.5' stroke='#64748B' stroke-width='1.7' stroke-linejoin='round'/>"
    "<path d='M8.5 12H15M8.5 15.5H13' stroke='#64748B' stroke-width='1.6' stroke-linecap='round'/>"
    "</svg>"
)
SVG_INFO_MINI = (
    "<svg width='15' height='15' viewBox='0 0 20 20' fill='none' style='flex-shrink:0;'>"
    "<circle cx='10' cy='10' r='7.8' stroke='#64748B' stroke-width='1.6'/>"
    "<path d='M10 9.2V13.8' stroke='#64748B' stroke-width='1.6' stroke-linecap='round'/>"
    "<circle cx='10' cy='6.4' r='1' fill='#64748B'/>"
    "</svg>"
)
SVG_AVATAR = (
    "<svg width='18' height='18' viewBox='0 0 24 24' fill='none'>"
    "<circle cx='12' cy='8.5' r='3.5' stroke='#64748B' stroke-width='1.8'/>"
    "<path d='M5.5 19.5C6.5 16.3 9 14.5 12 14.5C15 14.5 17.5 16.3 18.5 19.5' stroke='#64748B' stroke-width='1.8' stroke-linecap='round'/>"
    "</svg>"
)
SVG_RADAR = (
    "<svg width='16' height='16' viewBox='0 0 20 20' fill='none' style='flex-shrink:0;'>"
    "<circle cx='10' cy='10' r='7.5' stroke='#64748B' stroke-width='1.5'/>"
    "<circle cx='10' cy='10' r='4.2' stroke='#94A3B8' stroke-width='1.4'/>"
    "<circle cx='10' cy='10' r='1.5' fill='#64748B'/>"
    "<path d='M10 10L14.8 5.2' stroke='#64748B' stroke-width='1.5' stroke-linecap='round'/>"
    "</svg>"
)
SVG_SPINNER_RING = (
    "<svg width='38' height='38' viewBox='0 0 40 40' fill='none' style='flex-shrink:0;'>"
    "<g stroke-width='2.6' stroke-linecap='round'>"
    "<line x1='20' y1='4' x2='20' y2='9' stroke='#CBD5E1'/>"
    "<line x1='28' y1='6.1' x2='25.5' y2='10.5' stroke='#CBD5E1'/>"
    "<line x1='33.9' y1='12' x2='29.5' y2='14.5' stroke='#D5DEE8'/>"
    "<line x1='36' y1='20' x2='31' y2='20' stroke='#DCE4EE'/>"
    "<line x1='33.9' y1='28' x2='29.5' y2='25.5' stroke='#E2E8F0'/>"
    "<line x1='28' y1='33.9' x2='25.5' y2='29.5' stroke='#E2E8F0'/>"
    "<line x1='20' y1='36' x2='20' y2='31' stroke='#E8EEF5'/>"
    "<line x1='12' y1='33.9' x2='14.5' y2='29.5' stroke='#E8EEF5'/>"
    "<line x1='6.1' y1='28' x2='10.5' y2='25.5' stroke='#E2E8F0'/>"
    "<line x1='4' y1='20' x2='9' y2='20' stroke='#DCE4EE'/>"
    "<line x1='6.1' y1='12' x2='10.5' y2='14.5' stroke='#D5DEE8'/>"
    "<line x1='12' y1='6.1' x2='14.5' y2='10.5' stroke='#CBD5E1'/>"
    "</g></svg>"
)
SVG_MINI_DOC = (
    "<svg width='15' height='15' viewBox='0 0 20 20' fill='none' style='flex-shrink:0;'>"
    "<path d='M5.5 3H11.5L15 6.5V16.5C15 17.05 14.55 17.5 14 17.5H5.5C4.95 17.5 4.5 17.05 4.5 16.5V4C4.5 3.45 4.95 3 5.5 3Z' stroke='#64748B' stroke-width='1.5' stroke-linejoin='round'/>"
    "<path d='M7.5 10H12M7.5 13H10.5' stroke='#64748B' stroke-width='1.4' stroke-linecap='round'/>"
    "</svg>"
)
SVG_MINI_IMG = (
    "<svg width='15' height='15' viewBox='0 0 20 20' fill='none' style='flex-shrink:0;'>"
    "<rect x='3' y='4' width='14' height='12' rx='2' stroke='#64748B' stroke-width='1.5'/>"
    "<circle cx='7.2' cy='8.2' r='1.3' fill='#64748B'/>"
    "<path d='M4.5 14.5L8.2 10.8L10.8 13.2L13 11L15.8 14.5' stroke='#64748B' stroke-width='1.4' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)
SVG_TAG = (
    "<svg width='15' height='15' viewBox='0 0 20 20' fill='none' style='flex-shrink:0;'>"
    "<path d='M3.5 10.5V4.8C3.5 4.08 4.08 3.5 4.8 3.5H10.5L16.7 9.7C17.2 10.2 17.2 11 16.7 11.5L11.5 16.7C11 17.2 10.2 17.2 9.7 16.7L3.5 10.5Z' stroke='#64748B' stroke-width='1.5' stroke-linejoin='round'/>"
    "<circle cx='7.2' cy='7.2' r='1.1' fill='#64748B'/>"
    "</svg>"
)
SVG_PENCIL = (
    "<svg width='15' height='15' viewBox='0 0 20 20' fill='none' style='flex-shrink:0;'>"
    "<path d='M13.6 3.9L16.1 6.4L7.2 15.3L4 16L4.7 12.8L13.6 3.9Z' stroke='#64748B' stroke-width='1.5' stroke-linejoin='round'/>"
    "<path d='M11.8 5.7L14.3 8.2' stroke='#64748B' stroke-width='1.4'/>"
    "</svg>"
)

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* An menu mac dinh, deploy, footer va dong huong dan Ctrl+Enter cua textarea */
#MainMenu, footer,
[data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], [data-testid="InputInstructions"] {{
    display: none !important;
}}
[data-testid="stHeader"],
[data-testid="stToolbar"],
.stAppToolbar {{
    background: transparent !important;
    border-bottom: none !important;
    height: 2.75rem !important;
    pointer-events: none !important;
}}
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] *,
[data-testid="collapsedControl"],
[data-testid="collapsedControl"] *,
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] * {{
    pointer-events: auto !important;
    visibility: visible !important;
    opacity: 1 !important;
}}
[data-testid="stExpandSidebarButton"] button,
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {{
    background: #FFFFFF !important;
    border: 1px solid #D0D7DE !important;
    border-radius: 8px !important;
    color: #1F2328 !important;
    width: 36px !important;
    height: 36px !important;
    min-width: 36px !important;
    min-height: 36px !important;
    padding: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}}
[data-testid="stExpandSidebarButton"] button:hover,
[data-testid="collapsedControl"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {{
    border-color: #0969DA !important;
    color: #0969DA !important;
    background: #EFF6FF !important;
}}

html, body, [data-testid="stAppViewContainer"], .stApp {{
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
    font-size: 16px !important;
}}
.block-container,
[data-testid="stMainBlockContainer"] {{
    max-width: 100% !important;
    width: 100% !important;
    padding: 0.75rem 2.25rem 2.5rem 2.25rem !important;
}}

/* Sidebar bat/tat duoc (chi hien o Tab 2) */
[data-testid="stSidebar"] {{
    background-color: #F6F8FA !important;
    border-right: 1px solid #D0D7DE !important;
}}
.stApp:not(:has([data-testid="stExpandSidebarButton"])):not(:has([data-testid="collapsedControl"])) section[data-testid="stSidebar"] {{
    width: 280px !important;
    min-width: 276px !important;
    max-width: 286px !important;
}}
[data-testid="stSidebarContent"] {{
    background-color: #F6F8FA !important;
    padding-top: 0.4rem !important;
}}
[data-testid="stSidebarUserContent"] {{
    padding: 0.4rem 1.05rem 1.5rem 1.05rem !important;
}}
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {{
    gap: 0.55rem !important;
}}
.sb-section-label {{
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #656D76;
    margin: 0.25rem 0 0.25rem 0.1rem;
}}
.sb-divider {{
    border: none;
    border-top: 1px solid #D0D7DE;
    margin: 0.75rem 0 0.65rem 0;
}}
[data-testid="stSidebarUserContent"] button[data-testid^="stBaseButton"] {{
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: flex-start !important;
    text-align: left !important;
    border-radius: 10px !important;
    padding: 0.72rem 0.95rem !important;
    min-height: 0 !important;
    line-height: 1.35 !important;
    box-shadow: none !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid^="stBaseButton"] > div,
[data-testid="stSidebarUserContent"] button[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] {{
    width: 100% !important;
    text-align: left !important;
    display: block !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid^="stBaseButton"] p {{
    width: 100% !important;
    text-align: left !important;
    margin: 0 !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid^="stBaseButton"] p:first-child {{
    font-size: 0.95rem !important;
    font-weight: 700 !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid^="stBaseButton"] p:last-child {{
    font-size: 0.83rem !important;
    font-weight: 400 !important;
    margin-top: 2px !important;
    color: #656D76 !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid="stBaseButton-secondary"] {{
    background: #FFFFFF !important;
    border: 1px solid #D0D7DE !important;
    color: #1F2328 !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid="stBaseButton-secondary"]:hover {{
    border-color: #0969DA !important;
    background: #F8FBFF !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid="stBaseButton-primary"] {{
    background: #EFF6FF !important;
    border: 1.5px solid #0969DA !important;
    color: #0969DA !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid="stBaseButton-primary"] p:first-child,
[data-testid="stSidebarUserContent"] button[data-testid="stBaseButton-primary"] p:last-child {{
    color: #0969DA !important;
}}
[data-testid="stSidebarUserContent"] button[data-testid="stBaseButton-primary"]:hover {{
    background: #DBEAFE !important;
    border-color: #0969DA !important;
    color: #0969DA !important;
}}

/* Cho phep cot phai Tab 1 dung position: sticky hoat dong on dinh */
[data-testid="stHorizontalBlock"] {{
    align-items: flex-start;
}}
.st-key-tab1_right_sticky {{
    position: sticky !important;
    top: 1.25rem !important;
}}

/* Thanh dieu huong tren cung nen trang full-bleed sat mep tren + Underline Tabs co icon SVG */
.st-key-top_underline_header {{
    background: #FFFFFF !important;
    border-bottom: 1px solid #E2E8F0 !important;
    width: calc(100% + 4.5rem) !important;
    max-width: none !important;
    margin: -1.75rem -2.25rem 1.65rem -2.25rem !important;
    padding: 0.45rem 2.25rem 0 2.25rem !important;
    box-sizing: border-box !important;
}}
/* Khi thu gon sidebar o Tab 2, chừa khoang cho nut mo lai (») khong cham tab */
.stApp:has([data-testid="stExpandSidebarButton"]) .st-key-top_underline_header,
.stApp:has([data-testid="collapsedControl"]) .st-key-top_underline_header {{
    padding-left: 4.35rem !important;
}}
.st-key-top_underline_header [data-testid="stHorizontalBlock"] {{
    align-items: flex-end !important;
    gap: 1rem !important;
    padding-bottom: 0 !important;
    margin-bottom: 0 !important;
}}
.st-key-top_underline_header [data-testid="stColumn"] > div,
.st-key-top_underline_header [data-testid="stVerticalBlock"] {{
    gap: 0 !important;
    padding-bottom: 0 !important;
    margin-bottom: 0 !important;
}}
.st-key-underline_tabs_row {{
    gap: 2.2rem !important;
    align-items: flex-end !important;
    margin-bottom: -1px !important;
    padding-bottom: 0 !important;
}}
.st-key-underline_tabs_row [data-testid="stElementContainer"],
.st-key-underline_tabs_row [data-testid="stButton"] {{
    width: auto !important;
    margin-bottom: 0 !important;
    padding-bottom: 0 !important;
    display: flex !important;
    align-items: flex-end !important;
}}
.st-key-underline_tabs_row button[data-testid^="stBaseButton"] {{
    display: inline-flex !important;
    align-items: center !important;
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    border-bottom: 3.2px solid transparent !important;
    padding: 0.85rem 0.25rem !important;
    margin-bottom: 0 !important;
    min-height: 0 !important;
    box-shadow: none !important;
    white-space: nowrap !important;
    transition: color 0.15s ease, border-color 0.15s ease !important;
}}
.st-key-nav_tab1 button::before {{
    content: "";
    display: inline-block;
    width: 22px;
    height: 22px;
    margin-right: 9px;
    flex-shrink: 0;
    background: url("{URI_TAB_CHECK}") center/contain no-repeat;
}}
.st-key-nav_tab2 button::before {{
    content: "";
    display: inline-block;
    width: 22px;
    height: 22px;
    margin-right: 9px;
    flex-shrink: 0;
    background: url("{URI_TAB_NET}") center/contain no-repeat;
}}
.st-key-underline_tabs_row button[data-testid^="stBaseButton"] p {{
    font-size: 19px !important;
    line-height: 1.25 !important;
    margin: 0 !important;
}}
.st-key-underline_tabs_row button[data-testid="stBaseButton-primary"] {{
    background: transparent !important;
    color: #0F172A !important;
    border-bottom: 3.2px solid #2563EB !important;
}}
.st-key-underline_tabs_row button[data-testid="stBaseButton-primary"] p {{
    font-weight: 700 !important;
    color: #0F172A !important;
}}
.st-key-underline_tabs_row button[data-testid="stBaseButton-primary"]:hover {{
    background: transparent !important;
    color: #0F172A !important;
}}
.st-key-underline_tabs_row button[data-testid="stBaseButton-secondary"] {{
    background: transparent !important;
    color: #64748B !important;
    border-bottom: 3.2px solid transparent !important;
}}
.st-key-underline_tabs_row button[data-testid="stBaseButton-secondary"] p {{
    font-weight: 500 !important;
    color: #64748B !important;
}}
.st-key-underline_tabs_row button[data-testid="stBaseButton-secondary"]:hover {{
    background: transparent !important;
    color: #0F172A !important;
}}
.st-key-underline_tabs_row button[data-testid="stBaseButton-secondary"]:hover p {{
    color: #0F172A !important;
}}

/* Goc tren ben phai Header: Trang thai cho (badge + avatar) & Trang thai ket qua (2 nut icon) */
.st-key-header_meta_row {{
    padding-bottom: 0.72rem !important;
    align-items: center !important;
}}
.header-wait-wrap {{
    display: inline-flex;
    align-items: center;
    gap: 0.65rem;
}}
.header-wait-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 0.42rem 0.95rem;
    font-size: 0.88rem;
    font-weight: 500;
    color: #475569;
    white-space: nowrap;
}}
.header-avatar-btn {{
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}

.st-key-btn_direct_text button,
.st-key-btn_upload_new button {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #D0D7DE !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.48rem 0.95rem !important;
    min-height: 2.45rem !important;
    white-space: nowrap !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}}
.st-key-btn_direct_text button p,
.st-key-btn_upload_new button p {{
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
}}
.st-key-btn_direct_text button::before {{
    content: "";
    display: inline-block;
    width: 18px;
    height: 18px;
    margin-right: 8px;
    flex-shrink: 0;
    background: url("{URI_KEYBOARD}") center/contain no-repeat;
}}
.st-key-btn_upload_new button::before {{
    content: "";
    display: inline-block;
    width: 18px;
    height: 18px;
    margin-right: 8px;
    flex-shrink: 0;
    background: url("{URI_FOLDER}") center/contain no-repeat;
}}
.st-key-btn_direct_text button:hover,
.st-key-btn_upload_new button:hover {{
    background: #F8FAFC !important;
    border-color: #2563EB !important;
    color: #1D4ED8 !important;
}}

/* Nut hanh dong chinh mau xanh duong noi bat + icon kinh lup */
button[kind="primary"] {{
    background: linear-gradient(180deg, #2563EB 0%, #1D4ED8 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.98rem !important;
    min-height: 2.75rem !important;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28) !important;
}}
button[kind="primary"]:hover {{
    background: linear-gradient(180deg, #1D4ED8 0%, #1E40AF 100%) !important;
}}
.st-key-btn_analyze button {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
}}
.st-key-btn_analyze button > div,
.st-key-btn_analyze button [data-testid="stMarkdownContainer"] {{
    width: auto !important;
    flex: 0 0 auto !important;
}}
.st-key-btn_analyze button::before {{
    content: "";
    display: inline-block;
    width: 18px;
    height: 18px;
    flex-shrink: 0;
    background: url("{URI_ANALYZE}") center/contain no-repeat;
}}

/* Trang thai 1: Tieu de nhap lieu, o nhap text co bo dem goc duoi phai, va dropzone cao */
.input-title-row {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 1.15rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.7rem;
}}
.st-key-input_textarea_box {{
    position: relative !important;
    margin-bottom: 0.25rem !important;
}}
.st-key-input_textarea_box .stTextArea > div {{
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}}
.st-key-input_textarea_box .stTextArea textarea {{
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 14px !important;
    padding: 1.15rem 1.3rem 2.45rem 1.3rem !important;
    font-size: 0.98rem !important;
    line-height: 1.7 !important;
    color: #0F172A !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03) !important;
}}
.st-key-input_textarea_box .stTextArea textarea::placeholder {{
    color: #64748B !important;
}}
.st-key-input_textarea_box .stTextArea textarea:focus {{
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14) !important;
}}
.ta-live-counter {{
    position: absolute;
    right: 20px;
    bottom: 18px;
    z-index: 4;
    pointer-events: none;
    font-size: 0.84rem;
    font-weight: 500;
    color: #64748B;
    background: rgba(255, 255, 255, 0.92);
    padding: 1px 6px;
    border-radius: 6px;
    font-variant-numeric: tabular-nums;
}}

/* Dropzone cao, nen xam xanh nhat #F2F5FA, vien net dut, can giua cloud icon + chu Tieng Viet */
.st-key-input_dropzone [data-testid="stFileUploaderDropzone"] {{
    background: #F2F5FA !important;
    border: 1.5px dashed #CBD5E1 !important;
    border-radius: 14px !important;
    min-height: 192px !important;
    padding: 1.5rem 1.5rem !important;
    position: relative !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.55rem !important;
    text-align: center !important;
    cursor: pointer !important;
    transition: border-color 0.15s ease, background-color 0.15s ease !important;
}}
.st-key-input_dropzone [data-testid="stFileUploaderDropzone"]:hover {{
    border-color: #2563EB !important;
    background: #EFF6FF !important;
}}
.st-key-input_dropzone [data-testid="stFileUploaderDropzone"]::before {{
    content: "";
    display: block;
    width: 48px;
    height: 48px;
    margin: 0 auto !important;
    background: url("{URI_CLOUD_UP}") center/contain no-repeat;
    pointer-events: none;
}}
.st-key-input_dropzone [data-testid="stFileUploaderDropzoneInstructions"] {{
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.3rem !important;
    margin: 0 !important;
    pointer-events: none !important;
}}
.st-key-input_dropzone [data-testid="stFileUploaderDropzoneInstructions"] > * {{
    display: none !important;
}}
.st-key-input_dropzone [data-testid="stFileUploaderDropzoneInstructions"]::before {{
    content: "Kéo thả tệp vào đây hoặc bấm để chọn tệp";
    display: block;
    font-size: 1rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.35;
}}
.st-key-input_dropzone [data-testid="stFileUploaderDropzoneInstructions"]::after {{
    content: "Hỗ trợ tệp tối đa 200MB • DOCX, PDF, TXT, PNG, JPG, WEBP";
    display: block;
    font-size: 0.86rem;
    font-weight: 400;
    color: #64748B;
    line-height: 1.4;
}}
/* Cho nut Browse mac dinh phu kin vung dropzone (an opacity=0) de bam vao bat ky dau cung mo hop chon tep */
.st-key-input_dropzone [data-testid="stFileUploaderDropzone"] button {{
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    opacity: 0 !important;
    cursor: pointer !important;
    z-index: 3 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.st-key-input_dropzone [data-testid="stFileUploaderFile"] {{
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    padding: 0.45rem 0.8rem !important;
    margin-top: 0.45rem !important;
}}
.input-footer-info {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.88rem;
    color: #64748B;
    font-variant-numeric: tabular-nums;
}}

/* The trang bo goc mem & do bong nhe dung chung */
.gh-card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}}
.gh-kicker {{
    font-size: 0.88rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    margin: 1.25rem 0 0.65rem 0;
}}

/* Tab 1: Thanh phan bo tung cau & trang doc cuon doc 460px */
.bd-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.7rem;
}}
.bd-title {{ font-size: 1.12rem; font-weight: 700; color: #0F172A; }}
.bd-meta {{ font-size: 0.94rem; color: #64748B; font-variant-numeric: tabular-nums; }}
.bd-bar {{
    display: flex;
    width: 100%;
    height: 11px;
    border-radius: 999px;
    overflow: hidden;
    background: #E2E8F0;
    margin-bottom: 0.8rem;
}}
.bd-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 1.35rem;
    font-size: 0.94rem;
    color: #1E293B;
    font-variant-numeric: tabular-nums;
}}
.bd-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 0.42rem;
}}

.doc-scroll {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    font-size: 1.02rem;
    line-height: 1.95;
    color: #0F172A;
    max-height: 460px;
    overflow-y: auto;
    margin-top: 0.45rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}}
.doc-scroll p {{ margin: 0 0 1rem 0; }}
.doc-scroll p:last-child {{ margin-bottom: 0; }}
.hl-ai {{
    background: #FFEBE9;
    border-bottom: 2px solid #CF222E;
    padding: 1px 4px;
    border-radius: 4px;
}}
.hl-mix {{
    background: #FFF8C5;
    border-bottom: 2px solid #EAB308;
    padding: 1px 4px;
    border-radius: 4px;
}}
.hl-tag {{
    font-size: 0.82rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 5px;
    margin-left: 6px;
    vertical-align: middle;
    white-space: nowrap;
    border: 1px solid;
    font-variant-numeric: tabular-nums;
}}
.hl-tag-ai {{ background: #FFEBE9; color: #CF222E; border-color: #FFCECB; }}
.hl-tag-mix {{ background: #FFF8C5; color: #9A6700; border-color: #F5E0A3; }}

/* 4 the dac trung van ban chinh Tab 1 */
.stat4-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.2rem;
}}
.stat4-card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.035);
}}
.stat4-name {{ font-size: 0.9rem; color: #64748B; font-weight: 600; }}
.stat4-val {{
    font-size: 1.38rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0.25rem 0 0.28rem 0;
    font-variant-numeric: tabular-nums;
}}
.stat4-note {{ font-size: 0.86rem; line-height: 1.4; }}

/* Bang chi tiet phan tich tung cau cuon noi bo 340px */
.sent-tbl-wrap {{
    max-height: 340px;
    overflow-y: auto;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    background: #FFFFFF;
    margin-top: 0.6rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.035);
}}
.gh-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.95rem;
}}
.gh-table th {{
    position: sticky;
    top: 0;
    z-index: 2;
    text-align: left;
    font-size: 0.88rem;
    font-weight: 700;
    color: #1E293B;
    background: #F8FAFC;
    padding: 0.78rem 1rem;
    border-bottom: 1px solid #E2E8F0;
}}
.gh-table td {{
    padding: 0.76rem 1rem;
    border-bottom: 1px solid #F1F5F9;
    color: #0F172A;
    vertical-align: top;
    line-height: 1.55;
}}
.gh-table tr:last-child td {{ border-bottom: none; }}

/* Anh trich xuat kem van ban Tab 1 */
.st-key-tab1_thumbs [data-testid="stImage"] img {{
    height: 210px;
    width: 100%;
    object-fit: contain;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 8px;
}}
.st-key-tab1_hero_single [data-testid="stImage"] img {{
    width: 100% !important;
    height: auto !important;
    max-height: 560px !important;
    object-fit: contain;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 12px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}}
.st-key-tab1_hero_multi [data-testid="stImage"] img {{
    width: 100% !important;
    height: 340px !important;
    object-fit: contain;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 10px;
}}
.thumb-cap {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-top: -0.3rem;
    margin-bottom: 0.9rem;
    padding: 0.5rem 0.85rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    font-size: 0.9rem;
}}
.thumb-name {{
    color: #0F172A;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}}

/* Cot phai Tab 1: Card trang bo goc mem & do bong nhe */
.result-panel-top {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.45rem 1.55rem 1.4rem 1.55rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
}}
.rp-kicker {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.84rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    margin-bottom: 0.65rem;
}}
.rp-score-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    margin-bottom: 0.85rem;
}}
.rp-score-left {{
    display: inline-flex;
    align-items: center;
    gap: 0.65rem;
}}
.rp-score-big {{
    font-size: 2.85rem;
    font-weight: 800;
    line-height: 1;
    color: #0F172A;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}}

.temp-wrap {{ position: relative; margin: 0.35rem 0 0.4rem 0; }}
.temp-bar {{
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, #1A7F37 0%, #EAB308 45%, #F97316 75%, #CF222E 100%);
}}
.temp-bar-wait {{
    width: 100%;
    height: 9px;
    border-radius: 999px;
    background: #E2E8F0;
}}
.temp-knob {{
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 19px;
    height: 19px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 3px solid #1F2328;
    box-shadow: 0 1px 4px rgba(31, 35, 40, 0.3);
}}
.temp-axis {{
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    color: #64748B;
    margin-bottom: 1.05rem;
    font-variant-numeric: tabular-nums;
}}

.rp-branch-box {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.82rem 1rem;
    font-size: 0.94rem;
    color: #1E293B;
    margin-bottom: 1.05rem;
    font-variant-numeric: tabular-nums;
}}
.rp-branch-item {{
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
}}
.rp-section {{
    padding-top: 1rem;
    margin-top: 1rem;
    border-top: 1px solid #E2E8F0;
}}
.rp-info-box {{
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.82rem 0.95rem;
    font-size: 0.88rem;
    color: #475569;
    line-height: 1.48;
}}

/* Pill ngu nghia sach se, bo tron */
.pill {{
    display: inline-block;
    padding: 0.28rem 0.82rem;
    border-radius: 999px;
    font-size: 0.86rem;
    font-weight: 600;
    border: 1px solid;
    white-space: nowrap;
}}
.pill-green {{ background: #DCFCE7; color: #166534; border-color: #BBF7D0; }}
.pill-amber {{ background: #FEF3C7; color: #92400E; border-color: #FDE68A; }}
.pill-red {{ background: #FEE2E2; color: #B91C1C; border-color: #FECACA; }}
.pill-blue {{ background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }}
.pill-muted {{ background: #F1F5F9; color: #64748B; border-color: #E2E8F0; }}
.pill-row {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}

/* Tab 2: Tieu de 27px, muc 18px, trai rong 100% vung chinh */
.t2-heading {{
    font-size: 1.7rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0;
}}
.t2-sub {{
    font-size: 0.98rem;
    color: #64748B;
    margin: 0.25rem 0 1.25rem 0;
}}
.t2-sec-title {{
    font-size: 1.12rem;
    font-weight: 700;
    color: #0F172A;
    margin: 1.35rem 0 0.7rem 0;
}}

.step-badge {{
    display: inline-block;
    font-size: 0.82rem;
    font-weight: 700;
    color: #0969DA;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    padding: 0.18rem 0.65rem;
    border-radius: 6px;
    letter-spacing: 0.03em;
}}
.pipe-card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.2rem 1.45rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}}
.pipe-card-accent {{
    border-left: 3.5px solid #0969DA;
}}
.pipe-card-final {{
    background: #F8FAFC;
    border-left: 3.5px solid #0969DA;
}}
.pipe-hdr {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.65rem;
}}
.pipe-title {{ font-size: 1.1rem; font-weight: 700; color: #0F172A; }}
.pipe-arrow-v {{
    text-align: center;
    color: #64748B;
    font-size: 1.25rem;
    line-height: 1.3;
    padding: 0.25rem 0;
}}
.pipe-chip {{
    display: inline-block;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 7px;
    padding: 0.24rem 0.68rem;
    font-size: 0.92rem;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
}}
.pipe-grid2 {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.5rem 1.8rem;
    font-size: 0.98rem;
    color: #0F172A;
    line-height: 1.5;
}}

/* 4 the buoc ngang + 4 the metric + 3 the cay RF */
.hflow-row {{
    display: flex;
    align-items: stretch;
    gap: 0.6rem;
    margin-bottom: 0.4rem;
}}
.hflow-card {{
    flex: 1;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}}
.hflow-text {{
    font-size: 0.97rem;
    font-weight: 600;
    color: #0F172A;
    margin-top: 0.55rem;
    line-height: 1.42;
}}
.hflow-arrow {{
    display: flex;
    align-items: center;
    color: #64748B;
    font-size: 1.15rem;
    font-weight: 600;
}}

.kpi4-row {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
    margin-bottom: 0.4rem;
}}
.kpi4-card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}}
.kpi4-label {{ font-size: 0.88rem; color: #64748B; font-weight: 600; }}
.kpi4-val {{
    font-size: 1.45rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0.25rem 0 0.2rem 0;
    font-variant-numeric: tabular-nums;
}}
.kpi4-sub {{ font-size: 0.86rem; color: #64748B; }}

.rf3-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.95rem;
}}
.rf3-card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}}
.rf3-head {{
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 0.45rem;
    font-size: 1rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.7rem;
}}
.rf3-cond {{
    font-size: 0.92rem;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    line-height: 1.45;
}}
.rf3-arr {{ color: #64748B; font-size: 0.95rem; margin: 0.2rem 0; }}
.rf3-leaf {{
    display: inline-block;
    margin-top: 0.35rem;
    padding: 0.28rem 0.8rem;
    border-radius: 7px;
    font-size: 0.9rem;
    font-weight: 700;
}}

.dt-chain {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}}
.dt-node-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.8rem;
    padding: 0.65rem 1rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    font-size: 0.96rem;
}}
.dt-node-leaf {{
    background: #EFF6FF;
    border: 1.5px solid #0969DA;
    color: #0969DA;
    font-weight: 700;
}}
.chart-frame {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.9rem 1.05rem 0.4rem 1.05rem;
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
DOC_EXTS = (".docx", ".pdf", ".txt")

# Bang nhan ngu nghia GitHub Light Mode
ALERT_META = {
    0: ("Thấp", "#1A7F37", "pill-green"),
    1: ("Trung bình", "#9A6700", "pill-amber"),
    2: ("Cao", "#CF222E", "pill-red"),
}

USER_TRAIT_MAP = {
    "Co_van_ban_AI": ("Văn bản AI", "pill-red"),
    "Co_anh_AI": ("Ảnh AI", "pill-red"),
    "Tu_lam_goc": ("Tự viết gốc", "pill-green"),
    "Tron_lan_nguoi_AI": ("Trộn lẫn", "pill-amber"),
}

STAT_READABLE = {
    "burstiness": "Burstiness",
    "cv_sentence_len": "CV độ dài câu",
    "ttr": "Đa dạng từ (TTR)",
    "avg_word_len": "Độ dài từ TB",
    "avg_sent_len": "Độ dài câu TB",
    "ai_connector_density": "Mật độ từ nối",
    "punct_ratio": "Tỷ lệ dấu câu",
    "hapax_ratio": "Tỷ lệ từ dùng 1 lần",
}

CLUSTER_NAMES = {
    0: "Cụm 0 (Thiên về AI)",
    1: "Cụm 1 (Tự nhiên)",
    2: "Cụm 2 (Trung tính)",
}

FEATURE_NAMES_137 = (
    [f"SVD văn bản #{i + 1}" for i in range(config.SVD_COMPONENTS)]
    + [STAT_READABLE[k] for k in TEXT_STAT_NAMES]
    + [f"PCA ảnh #{i + 1}" for i in range(config.PCA_COMPONENTS)]
    + ["Cờ có hình ảnh"]
)


# ==============================================================================
# 1. Nap mo hinh da huan luyen (.joblib), MobileNetV2 va du lieu nen tap train
# ==============================================================================
@st.cache_resource(show_spinner="Đang khởi tạo hệ thống...")
def load_artifacts():
    missing = [
        p.name
        for p in list(config.PREPROCESSOR_PATHS.values()) + list(config.BEST_MODEL_PATHS.values())
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError("Thiếu tệp mô hình trong models/: " + ", ".join(missing))

    preprocessors = {k: joblib.load(p) for k, p in config.PREPROCESSOR_PATHS.items()}
    best_models = {k: joblib.load(p) for k, p in config.BEST_MODEL_PATHS.items()}

    weights = models.MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights)
    backbone.classifier = nn.Identity()
    backbone.eval()
    img_preprocess = weights.transforms()
    return preprocessors, best_models, backbone, img_preprocess


@st.cache_resource(show_spinner="Đang nạp bộ 6 thuật toán...")
def load_extra_models():
    missing = [p.name for p in config.EXTRA_MODEL_PATHS.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu tệp mô hình bổ sung trong models/: " + ", ".join(missing))
    return {k: joblib.load(p) for k, p in config.EXTRA_MODEL_PATHS.items()}


@st.cache_resource(show_spinner=False)
def load_reference_training_data():
    train_npz = config.PROCESSED_DIR / "features_train.npz"
    if train_npz.is_file():
        tr = np.load(train_npz, allow_pickle=False)
        return {
            "X_train": tr["X_scaled"].astype(np.float32),
            "y_task3": tr["y_task3"].astype(np.int64),
            "is_real": True,
        }
    rng = np.random.default_rng(config.RANDOM_STATE)
    return {
        "X_train": rng.normal(0.0, 1.0, size=(300, 137)).astype(np.float32),
        "y_task3": rng.integers(0, 3, size=300, dtype=np.int64),
        "is_real": False,
    }


# ==============================================================================
# 2. Doc tep dau vao (.docx, .pdf, .txt) va loc anh hop le (>= 64x64 px)
# ==============================================================================
def decode_and_filter_image(raw_bytes, seen_hashes):
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest in seen_hashes:
        return None, "duplicate"
    seen_hashes.add(digest)
    try:
        im = Image.open(io.BytesIO(raw_bytes))
        im.load()
        im = im.convert("RGB")
    except Exception:
        return None, "invalid"
    w, h = im.size
    if w < config.MIN_IMG_SIZE or h < config.MIN_IMG_SIZE:
        return None, "small"
    return im, "ok"


def parse_docx_bytes(file_bytes):
    doc = Document(io.BytesIO(file_bytes))
    blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" ".join(cells))
    raw_text = "\n\n".join(blocks)

    valid_images, skipped_small, seen_hashes = [], 0, set()
    for part in doc.part.package.parts:
        if str(part.partname).startswith("/word/media/") and str(part.content_type).startswith("image/"):
            im, status = decode_and_filter_image(part.blob, seen_hashes)
            if status == "ok":
                valid_images.append(im)
            elif status == "small":
                skipped_small += 1
    return raw_text, valid_images, skipped_small


def parse_pdf_bytes(file_bytes):
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    if doc.needs_pass:
        doc.close()
        raise ValueError("Tệp PDF được bảo vệ bằng mật khẩu.")
    page_texts, valid_images, skipped_small = [], [], 0
    seen_xrefs, seen_hashes = set(), set()
    try:
        for page in doc:
            page_h = page.rect.height
            blocks = sorted(
                page.get_text("blocks"),
                key=lambda b: (round(b[1], 1), round(b[0], 1)),
            )
            for b in blocks:
                if b[6] != 0:
                    continue
                y0, txt = b[1], b[4].strip()
                if not txt:
                    continue
                # Bo qua so trang dung rieng o chan trang PDF (khong co trong .docx paragraphs)
                if y0 > page_h * 0.88 and re.fullmatch(r"\d{1,4}", txt):
                    continue
                # Loai bo day dau cham dan muc luc (.......) de khong lam no punct_ratio
                txt = re.sub(r"(?:\.\s*){4,}", " ", txt)
                # Noi lai cac dong bi ngat mem theo le trang trong cung mot doan
                txt = re.sub(r"-\s*\n\s*", "-", txt)
                txt = re.sub(r"\s*\n\s*", " ", txt)
                txt = re.sub(r"\s+", " ", txt).strip()
                if txt:
                    page_texts.append(txt)
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    raw_bytes = doc.extract_image(xref).get("image")
                except Exception:
                    continue
                if not raw_bytes:
                    continue
                im, status = decode_and_filter_image(raw_bytes, seen_hashes)
                if status == "ok":
                    valid_images.append(im)
                elif status == "small":
                    skipped_small += 1
    finally:
        doc.close()
    return "\n\n".join(page_texts), valid_images, skipped_small


def parse_txt_bytes(file_bytes):
    for enc in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            return file_bytes.decode(enc)
        except Exception:
            continue
    return ""


def parse_uploaded_images(uploaded_files):
    valid_images, image_names, skipped_small, skipped_invalid = [], [], [], []
    seen_hashes = set()
    for uf in uploaded_files:
        im, status = decode_and_filter_image(uf.getvalue(), seen_hashes)
        if status == "ok":
            valid_images.append(im)
            image_names.append(uf.name)
        elif status == "small":
            skipped_small.append(uf.name)
        elif status == "invalid":
            skipped_invalid.append(uf.name)
    return valid_images, image_names, skipped_small, skipped_invalid


# ==============================================================================
# 3. Trich xuat dac trung & suy luan truc tiep 6 thuat toan (giu nguyen logic ML)
# ==============================================================================
def extract_image_embeddings(valid_images, backbone, img_preprocess):
    if not valid_images:
        return None
    tensors = [img_preprocess(im) for im in valid_images]
    with torch.no_grad():
        return backbone(torch.stack(tensors)).cpu().numpy().astype(np.float32)


def extract_multimodal_features(
    raw_text, valid_images, preprocessors, backbone, img_preprocess, embs=None
):
    clean_text = normalize_text(raw_text)
    X_tfidf = preprocessors["text_vectorizer"].transform([clean_text])
    X_svd = preprocessors["text_svd"].transform(X_tfidf).astype(np.float32)

    raw_stats = extract_text_stats(clean_text)
    X_stat = preprocessors["text_stat_scaler"].transform(raw_stats.reshape(1, -1)).astype(np.float32)
    X_text = np.hstack([X_svd, X_stat]).astype(np.float32)

    has_image = 1 if len(valid_images) > 0 else 0
    if has_image == 1:
        if embs is None:
            embs = extract_image_embeddings(valid_images, backbone, img_preprocess)
        mean_vec = embs.mean(axis=0)
        # Voi 1 anh duy nhat, dien std trung binh tap train (giong score_individual_images)
        # de tranh lech phan phoi voi mo hinh PCA huan luyen tren 5-8 anh/bai
        if len(embs) == 1:
            std_vec = preprocessors["image_pca"].mean_[1280:].astype(np.float32)
        else:
            std_vec = embs.std(axis=0)
        pooled = np.concatenate([mean_vec, std_vec]).reshape(1, -1).astype(np.float32)
        X_img_pca = preprocessors["image_pca"].transform(pooled).astype(np.float32)
        X_image = np.hstack([X_img_pca, np.array([[1.0]], dtype=np.float32)]).astype(np.float32)
    else:
        X_image = np.zeros((1, config.PCA_COMPONENTS + 1), dtype=np.float32)

    X_raw = np.hstack([X_text, X_image]).astype(np.float32)
    X_scaled = preprocessors["final_scaler"].transform(X_raw).astype(np.float32)
    return X_scaled, raw_stats, has_image, clean_text


def build_image_only_scaled_matrix(embs, preprocessors):
    n = len(embs)
    pca = preprocessors["image_pca"]
    scaler = preprocessors["final_scaler"]
    mean_std = np.tile(pca.mean_[1280:].astype(np.float32), (n, 1))
    pooled = np.hstack([embs, mean_std]).astype(np.float32)
    X_img_pca = pca.transform(pooled).astype(np.float32)
    X_img = np.hstack([X_img_pca, np.ones((n, 1), dtype=np.float32)])
    X_raw = np.hstack([np.zeros((n, 72), dtype=np.float32), X_img])
    X_scaled = scaler.transform(X_raw).astype(np.float32)
    X_scaled[:, :72] = 0.0
    return X_scaled


def score_individual_images(embs, preprocessors, best_models):
    if embs is None or len(embs) == 0:
        return []
    X_sc = build_image_only_scaled_matrix(embs, preprocessors)
    pct_arr = np.clip(best_models["task1"].predict(X_sc)[:, 1], 0.0, 100.0)
    return [{"pct_ai": float(pct_arr[i]), "is_ai": bool(pct_arr[i] >= 50.0)} for i in range(len(embs))]


def run_inference(X_scaled, has_image, best_models):
    raw_pred1 = best_models["task1"].predict(X_scaled)[0]
    clipped1 = np.clip(raw_pred1, 0.0, 100.0)
    pct_ai_text = float(clipped1[0])

    if has_image == 1:
        pct_ai_image = float(clipped1[1])
        pct_ai_overall = config.TEXT_WEIGHT * pct_ai_text + config.IMAGE_WEIGHT * pct_ai_image
    else:
        pct_ai_image = None
        pct_ai_overall = pct_ai_text

    pred2 = best_models["task2"].predict(X_scaled)[0].astype(int)
    if has_image == 0:
        pred2[config.TASK2_LABELS.index("Co_anh_AI")] = 0
    task2_flags = dict(zip(config.TASK2_LABELS, pred2.tolist()))

    alert_level = int(best_models["task3"].predict(X_scaled)[0])
    cluster_id = int(best_models["task4"].predict(X_scaled)[0])
    return {
        "pct_ai_text": pct_ai_text,
        "pct_ai_image": pct_ai_image,
        "pct_ai_overall": pct_ai_overall,
        "task2_flags": task2_flags,
        "alert_level": alert_level,
        "cluster_id": cluster_id,
    }


def trace_single_tree(tree_est, X_scaled, max_splits=None):
    """Trich xuat duong di that tu nut goc den nut la cua 1 cay quyet dinh."""
    tree = tree_est.tree_
    node_ids = tree_est.decision_path(X_scaled).indices
    x_row = X_scaled[0]
    steps = []
    for pos, nid in enumerate(node_ids):
        counts = tree.value[nid][0]
        total = float(counts.sum())
        probs = (counts / max(total, 1.0)).tolist()
        is_leaf = tree.children_left[nid] == tree.children_right[nid]
        if is_leaf:
            steps.append({
                "node_id": int(nid),
                "is_leaf": True,
                "pred_cls": int(np.argmax(counts)),
                "probs": probs,
                "n_samples": int(tree.n_node_samples[nid]),
            })
        else:
            f_idx = int(tree.feature[nid])
            thr = float(tree.threshold[nid])
            val = float(x_row[f_idx])
            went_left = (pos + 1 < len(node_ids)) and (node_ids[pos + 1] == tree.children_left[nid])
            steps.append({
                "node_id": int(nid),
                "is_leaf": False,
                "feature_idx": f_idx,
                "feature_name": FEATURE_NAMES_137[f_idx],
                "value": val,
                "threshold": thr,
                "op": "<=" if went_left else ">",
                "n_samples": int(tree.n_node_samples[nid]),
            })
    if max_splits is not None and len(steps) > max_splits + 1:
        steps = steps[:max_splits] + [steps[-1]]
    return steps


def extract_dt_path(dt_model, X_scaled):
    steps = trace_single_tree(dt_model, X_scaled)
    proba = dt_model.predict_proba(X_scaled)[0].tolist()
    return {"steps": steps, "pred_cls": int(np.argmax(proba)), "proba": [float(p) for p in proba]}


def extract_rf_detail(extra_models, X_scaled, has_image, image_only=False, X_img_batch=None):
    rf3 = extra_models["rf_task3"]
    votes_raw = np.array([int(est.predict(X_scaled)[0]) for est in rf3.estimators_])
    vote_counts = np.bincount(votes_raw, minlength=3).astype(int).tolist()
    n_trees = len(rf3.estimators_)
    proba3 = rf3.predict_proba(X_scaled)[0].tolist()
    pred_cls = int(np.argmax(proba3))

    # Chon 3 cay dai dien thuc te trong rung (2 cay theo lop thang + 1 cay khac phieu neu co)
    win_indices = np.where(votes_raw == pred_cls)[0].tolist()
    other_indices = np.where(votes_raw != pred_cls)[0].tolist()
    picked = win_indices[:2]
    if other_indices:
        picked.append(other_indices[0])
    elif len(win_indices) >= 3:
        picked.append(win_indices[2])
    while len(picked) < min(3, n_trees):
        picked.append(len(picked))

    rep_trees = []
    for t_idx in picked:
        est = rf3.estimators_[t_idx]
        t_steps = trace_single_tree(est, X_scaled, max_splits=2)
        rep_trees.append({
            "tree_num": int(t_idx) + 1,
            "vote_cls": int(votes_raw[t_idx]),
            "steps": t_steps,
        })

    fi = rf3.feature_importances_
    top5_idx = np.argsort(fi)[::-1][:5]
    top5_fi = [(FEATURE_NAMES_137[i], float(fi[i])) for i in top5_idx]

    if image_only and X_img_batch is not None:
        pct_img = float(np.mean(np.clip(extra_models["rf_task1"].predict(X_img_batch)[:, 1], 0.0, 100.0)))
        pct_txt, pct_all = None, pct_img
    else:
        raw1 = np.clip(extra_models["rf_task1"].predict(X_scaled)[0], 0.0, 100.0)
        pct_txt = float(raw1[0])
        pct_img = float(raw1[1]) if has_image == 1 else None
        pct_all = (config.TEXT_WEIGHT * pct_txt + config.IMAGE_WEIGHT * pct_img) if has_image == 1 else pct_txt

    win_ratio = vote_counts[pred_cls] / max(n_trees, 1)
    stability = "Ổn định" if win_ratio >= 0.55 else ("Khá ổn định" if win_ratio >= 0.42 else "Phân tán")

    rf2_pred = extra_models["rf_task2"].predict(X_scaled)[0].astype(int)
    if has_image == 0:
        rf2_pred[config.TASK2_LABELS.index("Co_anh_AI")] = 0
    rf2_flags = dict(zip(config.TASK2_LABELS, rf2_pred.tolist()))

    return {
        "n_trees": n_trees,
        "vote_counts": vote_counts,
        "pred_cls": pred_cls,
        "proba": [float(p) for p in proba3],
        "rep_trees": rep_trees,
        "top5_fi": top5_fi,
        "pct_ai_text": pct_txt,
        "pct_ai_image": pct_img,
        "pct_ai_overall": pct_all,
        "task2_flags": rf2_flags,
        "stability": stability,
    }


def extract_ridge_detail(ridge_model, X_scaled, image_only=False):
    target_idx = 1 if image_only else 0
    w = ridge_model.coef_[target_idx]
    x = X_scaled[0]
    b = float(ridge_model.intercept_[target_idx])
    contribs = w * x
    wx_sum = float(contribs.sum())
    raw_y = b + wx_sum
    clipped_y = float(np.clip(raw_y, 0.0, 100.0))

    # Bang thay so top 6 dac trung dong gop lon nhat theo tri tuyet doi
    top_abs_idx = np.argsort(np.abs(contribs))[::-1][:6]
    table_rows = [
        {
            "name": FEATURE_NAMES_137[i],
            "x_val": float(x[i]),
            "w_val": float(w[i]),
            "contrib": float(contribs[i]),
        }
        for i in top_abs_idx
    ]
    pos_idx = np.argsort(contribs)[::-1][:5]
    neg_idx = np.argsort(contribs)[:5]
    top_pos = [(FEATURE_NAMES_137[i], float(contribs[i])) for i in pos_idx if contribs[i] > 0.05]
    top_neg = [(FEATURE_NAMES_137[i], float(contribs[i])) for i in neg_idx if contribs[i] < -0.05]

    return {
        "target_name": "% AI Hình ảnh" if image_only else "% AI Văn bản",
        "intercept": b,
        "wx_sum": wx_sum,
        "raw_y": raw_y,
        "clipped_y": clipped_y,
        "table_rows": table_rows,
        "top_pos": top_pos,
        "top_neg": top_neg,
    }


def extract_svm_detail(svm3_model, svm2_model, X_scaled, has_image):
    scores = svm3_model.decision_function(X_scaled)[0].astype(float)
    pred_cls = int(np.argmax(scores))
    norms = [float(max(np.linalg.norm(svm3_model.coef_[i]), 1e-8)) for i in range(3)]
    dists = [float(scores[i] / norms[i]) for i in range(3)]
    intercepts = [float(svm3_model.intercept_[i]) for i in range(3)]

    pred2 = svm2_model.predict(X_scaled)[0].astype(int)
    if has_image == 0:
        pred2[config.TASK2_LABELS.index("Co_anh_AI")] = 0
    flags = dict(zip(config.TASK2_LABELS, pred2.tolist()))

    return {
        "scores": [float(s) for s in scores],
        "pred_cls": pred_cls,
        "norms": norms,
        "dists": dists,
        "intercepts": intercepts,
        "signed_dist": dists[pred_cls],
        "w_norm": norms[pred_cls],
        "flags": flags,
    }


def extract_kmeans_detail(kmeans_pipe, X_scaled):
    z3 = kmeans_pipe.named_steps["pca"].transform(X_scaled)[0]
    centers = kmeans_pipe.named_steps["kmeans"].cluster_centers_
    dists = [float(np.linalg.norm(z3 - c)) for c in centers]
    cid = int(np.argmin(dists))
    return {"z3": z3, "centers": centers, "dists": dists, "cluster_id": cid}


def extract_dbscan_detail(dbscan_detector, X_scaled, ref_data):
    pca = dbscan_detector["pca"]
    z3_new = pca.transform(X_scaled)[0]
    z3_train = pca.transform(ref_data["X_train"])

    eps = float(dbscan_detector["eps"])
    min_pts = int(dbscan_detector["min_samples"])
    dists_all = np.linalg.norm(z3_train - z3_new, axis=1)
    n_neighbors_eps = int((dists_all <= eps).sum())

    # 5 diem gan nhat trong tap huan luyen de hien thi o phan 3
    nearest5_idx = np.argsort(dists_all)[:5]
    nearest5 = [
        {
            "sample_id": f"Mẫu train #{int(idx) + 1}",
            "dist": float(dists_all[idx]),
            "in_eps": bool(dists_all[idx] <= eps),
        }
        for idx in nearest5_idx
    ]

    core_dists, core_idxs = dbscan_detector["nn"].kneighbors(z3_new.reshape(1, -1))
    nearest_core_dist = float(core_dists[0, 0])
    is_outlier = nearest_core_dist > eps
    label = -1 if is_outlier else int(dbscan_detector["core_labels"][core_idxs[0, 0]])

    return {
        "z3_new": z3_new,
        "z3_train": z3_train,
        "dists_all": dists_all,
        "eps": eps,
        "min_pts": min_pts,
        "n_neighbors_eps": n_neighbors_eps,
        "nearest5": nearest5,
        "nearest_core_dist": nearest_core_dist,
        "is_outlier": is_outlier,
        "label": label,
    }


def _build_sentence_scaled_matrix(texts, preprocessors):
    # Bien doi lo cau qua nhanh Van ban (TF-IDF -> SVD + dac trung hop le o cap cau)
    # Giu cac dac trung phan bo da cau (burstiness, cv, ttr, hapax) va nhanh anh o trung tinh 0
    n = len(texts)
    clean_sents = [normalize_text(s) for s in texts]
    X_tfidf = preprocessors["text_vectorizer"].transform(clean_sents)
    X_svd = preprocessors["text_svd"].transform(X_tfidf).astype(np.float32)

    stat_means = preprocessors["text_stat_scaler"].mean_.astype(np.float32)
    raw_stats = np.tile(stat_means, (n, 1))
    idx_wl = TEXT_STAT_NAMES.index("avg_word_len")
    idx_sl = TEXT_STAT_NAMES.index("avg_sent_len")
    idx_cd = TEXT_STAT_NAMES.index("ai_connector_density")
    idx_pr = TEXT_STAT_NAMES.index("punct_ratio")

    word_counts = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(clean_sents):
        words = _WORD_PATTERN.findall(s.lower())
        nw = len(words)
        word_counts[i] = nw
        if nw > 0:
            raw_stats[i, idx_wl] = float(np.mean([len(w) for w in words]))
            raw_stats[i, idx_sl] = float(nw)
            low = s.lower()
            raw_stats[i, idx_cd] = sum(low.count(p) for p in VI_AI_CONNECTORS) / (nw + 1e-6)
            raw_stats[i, idx_pr] = len(_PUNCT_PATTERN.findall(s)) / max(len(s), 1)

    X_stat = preprocessors["text_stat_scaler"].transform(raw_stats).astype(np.float32)
    X_full = np.hstack([X_svd, X_stat, np.zeros((n, config.PCA_COMPONENTS + 1), dtype=np.float32)])
    X_sc = preprocessors["final_scaler"].transform(X_full).astype(np.float32)
    X_sc[:, 72:] = 0.0
    return X_sc, word_counts


def score_sentences_ml(sentences, preprocessors, best_models):
    # Uoc luong xac suat AI lien tuc [1%, 99%] bang Ridge + LinearSVC da huan luyen
    # Ket hop 65% cau hien tai va 35% ngu canh 3 cau lan can de giam nhieu cau ngan
    n = len(sentences)
    if n == 0:
        return np.array([], dtype=np.float32)

    ridge = best_models["task1"]
    svm3 = best_models["task3"]

    def _predict_pct(X):
        ridge_p = np.clip(ridge.predict(X)[:, 0], 0.0, 100.0)
        dec = svm3.decision_function(X)
        exp_d = np.exp(dec - dec.max(axis=1, keepdims=True))
        probs = exp_d / exp_d.sum(axis=1, keepdims=True)
        svm_p = 50.0 * probs[:, 1] + 100.0 * probs[:, 2]
        return 0.55 * ridge_p + 0.45 * svm_p

    X_sent, word_counts = _build_sentence_scaled_matrix(sentences, preprocessors)
    p_sent = _predict_pct(X_sent)

    if n > 1:
        windows = [" ".join(sentences[max(0, i - 1):min(n, i + 2)]) for i in range(n)]
        X_win, _ = _build_sentence_scaled_matrix(windows, preprocessors)
        p_win = _predict_pct(X_win)
        pct = 0.65 * p_sent + 0.35 * p_win
    else:
        pct = p_sent

    short_damp = np.clip(word_counts / 5.0, 0.25, 1.0)
    return np.clip(pct * short_damp, 1.0, 99.0)


def analyze_sentences_structured(raw_text, mean_sent_len, preprocessors=None, best_models=None):
    paragraphs = [p.strip() for p in raw_text.splitlines() if p.strip()]
    para_raw = [split_sentences_vi(para) for para in paragraphs]
    flat_texts = [s for sents in para_raw for s in sents]

    use_ml = preprocessors is not None and best_models is not None and len(flat_texts) > 0
    ml_pcts = score_sentences_ml(flat_texts, preprocessors, best_models) if use_ml else None

    para_items, flat_rows = [], []
    n_low, n_mix, n_ai = 0, 0, 0
    idx = 0
    for sents in para_raw:
        sent_list = []
        for s in sents:
            h_score, reasons = score_sentence_suspicion(s, mean_sent_len)
            if use_ml:
                pct_exact = round(float(ml_pcts[idx]), 1)
                score = pct_exact / 100.0
                if not reasons and pct_exact >= 35.0:
                    reasons = ["tín hiệu văn phong từ mô hình Ridge + SVM"]
            else:
                score = h_score
                pct_exact = round(min(99.0, max(1.0, score * 100.0)), 1)
            idx += 1
            pct_tag = int(round(pct_exact))
            if pct_exact >= 60.0:
                cat = "ai"
                n_ai += 1
            elif pct_exact >= 35.0:
                cat = "mix"
                n_mix += 1
            else:
                cat = "human"
                n_low += 1
            item = {
                "stt": idx,
                "text": s,
                "n_words": len(s.split()),
                "score": score,
                "pct_exact": pct_exact,
                "pct_tag": pct_tag,
                "cat": cat,
                "reasons": reasons,
            }
            sent_list.append(item)
            flat_rows.append(item)
        para_items.append(sent_list)
    return para_items, flat_rows, n_low, n_mix, n_ai


def run_full_analysis(
    raw_text, valid_images, image_names, skipped_small, source_name,
    preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data
):
    t0 = time.perf_counter()
    has_text = bool(raw_text.strip())
    has_img = len(valid_images) > 0
    embs = extract_image_embeddings(valid_images, backbone, img_preprocess) if has_img else None
    per_img_scores = score_individual_images(embs, preprocessors, best_models) if has_img else []

    if has_text:
        X_scaled, raw_stats, has_image, clean_text = extract_multimodal_features(
            raw_text, valid_images, preprocessors, backbone, img_preprocess, embs=embs
        )
        primary = run_inference(X_scaled, has_image, best_models)
        image_only = False
        X_img_batch = None
        mean_sl = float(raw_stats[TEXT_STAT_NAMES.index("avg_sent_len")])
        sentences_info, flat_sentences, n_low, n_mix, n_ai = analyze_sentences_structured(
            raw_text, mean_sl, preprocessors=preprocessors, best_models=best_models
        )
    else:
        X_img_batch = build_image_only_scaled_matrix(embs, preprocessors)
        if len(embs) >= 2:
            # Giu nguyen phuong sai [mean, std] thuc giua cac anh khi tai len nhieu anh
            pca = preprocessors["image_pca"]
            scaler = preprocessors["final_scaler"]
            pooled = np.concatenate([embs.mean(axis=0), embs.std(axis=0)]).reshape(1, -1).astype(np.float32)
            X_img_pca = pca.transform(pooled).astype(np.float32)
            X_img = np.hstack([X_img_pca, np.ones((1, 1), dtype=np.float32)])
            X_raw = np.hstack([np.zeros((1, 72), dtype=np.float32), X_img])
            X_scaled = scaler.transform(X_raw).astype(np.float32)
            X_scaled[:, :72] = 0.0
        else:
            X_scaled = X_img_batch[:1].astype(np.float32)
        raw_stats = np.zeros(len(TEXT_STAT_NAMES), dtype=np.float32)
        has_image = 1
        clean_text = ""
        image_only = True
        img_pct = float(np.mean([s["pct_ai"] for s in per_img_scores]))
        img_lvl = 0 if img_pct < 20.0 else (1 if img_pct <= 60.0 else 2)
        co_anh_ai = int(any(s["pct_ai"] >= 50.0 for s in per_img_scores) or img_pct >= 50.0)
        primary = {
            "pct_ai_text": None,
            "pct_ai_image": img_pct,
            "pct_ai_overall": img_pct,
            "task2_flags": {
                "Co_van_ban_AI": 0,
                "Co_anh_AI": co_anh_ai,
                "Tu_lam_goc": 0 if co_anh_ai else 1,
                "Tron_lan_nguoi_AI": 0,
            },
            "alert_level": img_lvl,
            "cluster_id": int(best_models["task4"].predict(X_scaled)[0]),
        }
        sentences_info, flat_sentences, n_low, n_mix, n_ai = [], [], 0, 0, 0

    dt_detail = extract_dt_path(extra_models["dt_task3"], X_scaled)
    rf_detail = extract_rf_detail(extra_models, X_scaled, has_image, image_only=image_only, X_img_batch=X_img_batch)
    ridge_detail = extract_ridge_detail(best_models["task1"], X_scaled, image_only=image_only)
    svm_detail = extract_svm_detail(best_models["task3"], best_models["task2"], X_scaled, has_image)
    km_detail = extract_kmeans_detail(best_models["task4"], X_scaled)
    db_detail = extract_dbscan_detail(extra_models["dbscan"], X_scaled, ref_data)

    return {
        "source_name": source_name,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "has_text": has_text,
        "image_only": image_only,
        "has_image": has_image,
        "valid_images": valid_images,
        "image_names": image_names,
        "skipped_small": skipped_small,
        "per_img_scores": per_img_scores,
        "X_scaled": X_scaled,
        "raw_stats": raw_stats,
        "primary": primary,
        "sentences_info": sentences_info,
        "flat_sentences": flat_sentences,
        "sent_counts": (n_low, n_mix, n_ai),
        "six": {
            "dt": dt_detail,
            "rf": rf_detail,
            "ridge": ridge_detail,
            "svm": svm_detail,
            "kmeans": km_detail,
            "dbscan": db_detail,
        },
        "elapsed_s": time.perf_counter() - t0,
    }


def render_document_html(para_items, show_highlight=True):
    if not para_items:
        return "<div class='doc-scroll' style='color:#656D76;'>Không có văn bản để hiển thị.</div>"
    p_html = []
    for sents in para_items:
        parts = []
        for item in sents:
            safe = html.escape(item["text"])
            if not show_highlight or item["cat"] == "human":
                parts.append(safe)
            elif item["cat"] == "ai":
                tip = html.escape("; ".join(item["reasons"]))
                parts.append(
                    f"<span class='hl-ai' title='{tip}'>{safe}</span>"
                    f"<span class='hl-tag hl-tag-ai'>[{item['pct_tag']}% AI]</span>"
                )
            else:
                tip = html.escape("; ".join(item["reasons"]))
                parts.append(
                    f"<span class='hl-mix' title='{tip}'>{safe}</span>"
                    f"<span class='hl-tag hl-tag-mix'>[{item['pct_tag']}% AI]</span>"
                )
        p_html.append("<p>" + " ".join(parts) + "</p>")
    return "<div class='doc-scroll'>" + "".join(p_html) + "</div>"


# ==============================================================================
# 4. Cac ham ve bieu do truc quan tren bo nho RAM (bang mau GitHub Blue + Neutral)
# ==============================================================================
def style_ax(ax):
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D0D7DE")
    ax.spines["bottom"].set_color("#D0D7DE")
    ax.tick_params(colors="#656D76", labelsize=10)
    ax.grid(alpha=0.28, color="#D0D7DE", linestyle="-")


def plot_decision_tree_path(dt_detail):
    steps = dt_detail["steps"]
    n_steps = len(steps)
    fig, ax = plt.subplots(figsize=(11.2, max(4.6, n_steps * 0.96)), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, n_steps + 0.35)
    ax.axis("off")

    cls_names = ["Thấp", "Trung bình", "Cao"]
    for i, stp in enumerate(steps):
        y = n_steps - 1 - i
        if stp["is_leaf"]:
            c = stp["pred_cls"]
            box = mpatches.FancyBboxPatch(
                (1.5, y - 0.35), 7.0, 0.70,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor="#EFF6FF", edgecolor="#0969DA", linewidth=2.0,
            )
            ax.add_patch(box)
            p_txt = f"Thấp {stp['probs'][0]*100:.0f}%  |  Trung bình {stp['probs'][1]*100:.0f}%  |  Cao {stp['probs'][2]*100:.0f}%"
            ax.text(
                5.0, y + 0.1,
                f"Nút lá #{stp['node_id']}  ->  Nhãn dự đoán: {cls_names[c]}",
                ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0969DA",
            )
            ax.text(
                5.0, y - 0.16,
                f"{p_txt}  (n = {stp['n_samples']} mẫu train)",
                ha="center", va="center", fontsize=9.5, color="#656D76",
            )
        else:
            box = mpatches.FancyBboxPatch(
                (1.2, y - 0.33), 7.6, 0.66,
                boxstyle="round,pad=0.05,rounding_size=0.12",
                facecolor="#F6F8FA" if i == 0 else "#FFFFFF",
                edgecolor="#0969DA" if i == 0 else "#93C5FD",
                linewidth=1.6 if i == 0 else 1.25,
            )
            ax.add_patch(box)
            prefix = "Nút gốc" if i == 0 else f"Nút #{stp['node_id']}"
            ax.text(
                5.0, y + 0.1,
                f"{prefix}:  {stp['feature_name']}  {stp['op']}  {stp['threshold']:.3f}",
                ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1F2328",
            )
            ax.text(
                5.0, y - 0.15,
                f"Mẫu mới = {stp['value']:.3f}  (thỏa nhánh {stp['op']})",
                ha="center", va="center", fontsize=9.4, color="#656D76",
            )
            ax.annotate(
                "", xy=(5.0, y - 0.65), xytext=(5.0, y - 0.35),
                arrowprops=dict(arrowstyle="->", color="#0969DA", lw=1.7),
            )

    ax.set_title("Sơ đồ đường đi từ nút gốc đến nút lá (Decision Tree)", fontsize=12.2, fontweight="bold", color="#1F2328", pad=10)
    fig.tight_layout()
    return fig


def plot_random_forest_bars(rf_detail, show_importance=False):
    if show_importance:
        fi_items = rf_detail["top5_fi"][::-1]
        names = [x[0] for x in fi_items]
        vals = [x[1] * 100.0 for x in fi_items]
        fig, ax = plt.subplots(figsize=(11.2, 4.3), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        bar_colors = ["#CBD5E1", "#93C5FD", "#60A5FA", "#3B82F6", "#2563EB"][-len(vals):]
        bars = ax.barh(names, vals, color=bar_colors, height=0.54)
        style_ax(ax)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.26 + 0.5)
        ax.set_xlabel("Độ quan trọng đặc trưng (%)", fontsize=10.5, color="#656D76")
        ax.set_title("Top 5 đặc trưng quan trọng nhất (Random Forest)", fontsize=12, fontweight="bold", color="#1F2328", loc="left", pad=12)
        for b, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.025, b.get_y() + b.get_height() / 2.0, f"{v:.2f}%", va="center", ha="left", fontsize=10, fontweight="bold", color="#1F2328")
        fig.tight_layout()
        return fig

    n_t = max(rf_detail["n_trees"], 1)
    probas = rf_detail["proba"]
    win_cls = rf_detail["pred_cls"]
    rows = [
        (f"Thấp: {rf_detail['vote_counts'][0]} cây (TB {probas[0]*100:.1f}%)", rf_detail["vote_counts"][0], 0),
        (f"Trung bình: {rf_detail['vote_counts'][1]} cây (TB {probas[1]*100:.1f}%)", rf_detail["vote_counts"][1], 1),
        (f"Cao: {rf_detail['vote_counts'][2]} cây (TB {probas[2]*100:.1f}%)", rf_detail["vote_counts"][2], 2),
    ]
    labels = [r[0] for r in rows]
    counts = [r[1] for r in rows]
    # To xanh dam dung lop thang theo Soft Voting (trung binh xac suat 200 cay)
    colors = ["#2563EB" if i == win_cls else ("#60A5FA" if counts[i] == max(counts) else "#CBD5E1") for i in range(3)]

    fig, ax = plt.subplots(figsize=(11.2, 4.1), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.barh(labels, counts, color=colors, height=0.55)
    style_ax(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, n_t)
    ticks = sorted(set(np.linspace(0, n_t, 5, dtype=int).tolist()))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t} cây" if t == n_t else str(t) for t in ticks])
    ax.tick_params(axis="y", colors="#1F2328", labelsize=10.8)
    ax.set_title(f"Phân bổ phiếu bầu & xác suất trung bình (Soft Voting) từ {n_t} cây quyết định", fontsize=12, fontweight="bold", color="#1F2328", loc="left", pad=12)
    fig.tight_layout()
    return fig


def plot_ridge_contributions(ridge_detail):
    items = ridge_detail["top_neg"][::-1] + ridge_detail["top_pos"]
    if not items:
        items = [("Hệ số chặn b", ridge_detail["intercept"])]
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = ["#2563EB" if v > 0 else "#94A3B8" for v in vals]

    fig, ax = plt.subplots(figsize=(11.2, max(4.3, len(items) * 0.46 + 1.0)), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    bars = ax.barh(names, vals, color=colors, height=0.56)
    style_ax(ax)
    ax.grid(axis="y", visible=False)
    ax.axvline(0.0, color="#1F2328", linewidth=1.2)
    max_abs = max(abs(v) for v in vals) if vals else 1.0
    ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
    ax.set_xlabel("Đóng góp tuyến tính w_i · x_i (xanh: tăng % AI, xám: giảm % AI)", fontsize=10.2, color="#656D76")
    ax.set_title(
        f"Đóng góp tăng / giảm của từng đặc trưng (b = {ridge_detail['intercept']:.1f}  ->  y_hat = {ridge_detail['clipped_y']:.1f}%)",
        fontsize=11.6, fontweight="bold", color="#1F2328", loc="left", pad=12,
    )
    for bar, v in zip(bars, vals):
        off = max_abs * 0.03
        ax.text(
            v + off if v >= 0 else v - off,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
            fontsize=9.6, fontweight="bold", color="#1F2328",
        )
    fig.tight_layout()
    return fig


def plot_svm_margin_2d(svm3_model, svm_detail, X_scaled, ref_data):
    X_tr = ref_data["X_train"]
    y_tr = ref_data["y_task3"]
    c_win = svm_detail["pred_cls"]

    w1 = svm3_model.coef_[c_win].astype(np.float64)
    w1_norm = max(float(np.linalg.norm(w1)), 1e-8)
    u1 = w1 / w1_norm
    b1 = float(svm3_model.intercept_[c_win])

    other_scores = [(svm_detail["scores"][i], i) for i in range(3) if i != c_win]
    c_sec = max(other_scores)[1]
    w2 = svm3_model.coef_[c_sec].astype(np.float64)
    u2 = w2 - np.dot(w2, u1) * u1
    u2 = u2 / max(float(np.linalg.norm(u2)), 1e-8)

    x_tr_1 = (X_tr @ u1) + (b1 / w1_norm)
    x_tr_2 = X_tr @ u2
    f_tr = x_tr_1 * w1_norm
    x_new_1 = float((X_scaled[0] @ u1) + (b1 / w1_norm))
    x_new_2 = float(X_scaled[0] @ u2)
    margin_w = 1.0 / w1_norm

    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax)

    cls_names = ["Thấp", "Trung bình", "Cao"]
    c_map = {c_win: "#2563EB"}
    rem = [i for i in range(3) if i != c_win]
    c_map[rem[0]] = "#93C5FD"
    c_map[rem[1]] = "#CBD5E1"

    for cid in range(3):
        m = y_tr == cid
        ax.scatter(x_tr_1[m], x_tr_2[m], s=26, alpha=0.48, color=c_map[cid], label=f"Lớp {cls_names[cid]}", edgecolors="none")

    sv_mask = np.abs(f_tr) <= 1.05
    if sv_mask.any():
        sv_idx = np.where(sv_mask)[0][::max(1, int(sv_mask.sum() // 28))]
        ax.scatter(
            x_tr_1[sv_idx], x_tr_2[sv_idx], s=60, facecolors="none",
            edgecolors="#1E3A8A", linewidths=1.1, alpha=0.68, label="Điểm vùng lề (Support Vectors)",
        )

    ax.axvspan(-margin_w, margin_w, color="#EFF6FF", alpha=0.55, label="Vùng lề (-1 ≤ f(x) ≤ +1)")
    ax.axvline(0.0, color="#0969DA", linewidth=2.2, label=f"Ranh giới f_{cls_names[c_win]}(x) = 0")
    ax.axvline(margin_w, color="#64748B", linewidth=1.25, linestyle="--")
    ax.axvline(-margin_w, color="#64748B", linewidth=1.25, linestyle="--")

    ax.scatter(
        [x_new_1], [x_new_2], s=320, marker="*", color="#1E3A8A",
        edgecolors="#FFFFFF", linewidths=1.2, zorder=6, label="Mẫu mới",
    )
    ax.annotate(
        f"Mẫu mới\nf(x) = {svm_detail['scores'][c_win]:+.2f}",
        xy=(x_new_1, x_new_2), xytext=(x_new_1 + margin_w * 0.42, x_new_2 + 0.55),
        fontsize=9.6, fontweight="bold", color="#1F2328",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor="#0969DA", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#0969DA", lw=1.4),
    )

    ax.set_xlabel(f"Khoảng cách hình học có dấu tới siêu phẳng lớp '{cls_names[c_win]}' (d = f(x) / ||w||)", fontsize=10.2, color="#656D76")
    ax.set_ylabel("Trục phân tách trực giao", fontsize=10.2, color="#656D76")
    ax.set_title("Biểu đồ 2D ranh giới quyết định, vùng lề và vị trí mẫu mới (SVM)", fontsize=12, fontweight="bold", color="#1F2328", loc="left", pad=12)
    ax.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE", ncol=2)
    fig.tight_layout()
    return fig


def plot_kmeans_scatter(kmeans_pipe, km_detail, ref_data):
    pca = kmeans_pipe.named_steps["pca"]
    km = kmeans_pipe.named_steps["kmeans"]
    z3_tr = pca.transform(ref_data["X_train"])
    lbl_tr = km.predict(z3_tr)
    centers = km_detail["centers"]
    z_new = km_detail["z3"]
    c_win = km_detail["cluster_id"]

    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax)

    c_colors = {0: "#2563EB", 1: "#60A5FA", 2: "#94A3B8"}
    for cid in range(3):
        m = lbl_tr == cid
        ax.scatter(z3_tr[m, 0], z3_tr[m, 1], s=26, alpha=0.44, color=c_colors[cid], label=CLUSTER_NAMES[cid], edgecolors="none")
        ax.scatter(
            [centers[cid, 0]], [centers[cid, 1]], s=165, marker="o",
            facecolor="#EFF6FF", edgecolor=c_colors[cid], linewidths=2.0, zorder=5,
        )
        ax.scatter([centers[cid, 0]], [centers[cid, 1]], s=52, marker="+", color="#1F2328", linewidths=1.5, zorder=6)
        ax.text(centers[cid, 0] + 0.16, centers[cid, 1] + 0.16, f"Cụm {cid}", fontsize=10.2, fontweight="bold", color="#1F2328", zorder=6)

    ax.plot(
        [z_new[0], centers[c_win, 0]], [z_new[1], centers[c_win, 1]],
        linestyle="--", linewidth=2.0, color="#0969DA", zorder=5,
    )
    mid_x = (z_new[0] + centers[c_win, 0]) / 2.0
    mid_y = (z_new[1] + centers[c_win, 1]) / 2.0
    ax.text(
        mid_x, mid_y, f"d_3D = {km_detail['dists'][c_win]:.2f}",
        fontsize=9.6, fontweight="bold", color="#0969DA",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#BFDBFE", lw=0.9),
        zorder=7,
    )

    ax.scatter(
        [z_new[0]], [z_new[1]], s=340, marker="*", color="#1E3A8A",
        edgecolors="#FFFFFF", linewidths=1.3, zorder=7, label=f"Mẫu mới (Gán vào Cụm {c_win})",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Thành phần chính 1 (PC1)", fontsize=10.2, color="#656D76")
    ax.set_ylabel("Thành phần chính 2 (PC2)", fontsize=10.2, color="#656D76")
    ax.set_title("Vị trí mẫu mới so với 3 tâm cụm K-Means++ (chiếu 2D từ PCA(3))", fontsize=12, fontweight="bold", color="#1F2328", loc="left", pad=12)
    ax.legend(loc="upper right", fontsize=9.3, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")
    fig.tight_layout()
    return fig


def plot_dbscan_scatter(db_detail):
    z_tr = db_detail["z3_train"]
    z_new = db_detail["z3_new"]
    dists = db_detail["dists_all"]
    eps = db_detail["eps"]

    in_eps = dists <= eps
    out_eps = ~in_eps

    fig, ax = plt.subplots(figsize=(11.2, 5.1), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax)

    ax.scatter(z_tr[out_eps, 0], z_tr[out_eps, 1], s=24, alpha=0.38, color="#94A3B8", label="Ngoài ε trong PCA(3) (điểm trong vòng lệch PC3)", edgecolors="none")
    if in_eps.any():
        ax.scatter(
            z_tr[in_eps, 0], z_tr[in_eps, 1], s=44, alpha=0.88, color="#2563EB",
            label=f"Lân cận trong ε (3D, n = {db_detail['n_neighbors_eps']})",
            edgecolors="#FFFFFF", linewidths=0.4, zorder=4,
        )

    ring_c = "#CF222E" if db_detail["is_outlier"] else "#0969DA"
    circ = mpatches.Circle(
        (z_new[0], z_new[1]), radius=eps,
        facecolor=ring_c, alpha=0.09, edgecolor=ring_c,
        linestyle="--", linewidth=2.0, zorder=3,
        label=f"Hình chiếu vòng tròn ε = {eps:.1f}",
    )
    ax.add_patch(circ)
    ax.scatter(
        [z_new[0]], [z_new[1]], s=340, marker="*", color=ring_c,
        edgecolors="#1F2328", linewidths=1.1, zorder=6,
        label="Mẫu mới (Ngoại lai -1)" if db_detail["is_outlier"] else "Mẫu mới (Bình thường)",
    )

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Thành phần chính 1 (PC1)", fontsize=10.2, color="#656D76")
    ax.set_ylabel("Thành phần chính 2 (PC2)", fontsize=10.2, color="#656D76")
    ax.set_title("Biểu đồ mật độ DBSCAN (chiếu 2D PC1-PC2 từ không gian PCA(3))", fontsize=12, fontweight="bold", color="#1F2328", loc="left", pad=12)
    ax.legend(loc="upper right", fontsize=9.3, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")
    fig.tight_layout()
    return fig


# ==============================================================================
# 5. Cac ham tro giup giao dien & render Header dung chung, Tab 1, Tab 2
# ==============================================================================
def derive_submission_style(prim, six, image_only=False):
    if six["dbscan"]["is_outlier"]:
        note = (
            "Đặc trưng hình ảnh khác biệt rõ rệt so với nhóm bài chuẩn."
            if image_only
            else "Cách diễn đạt và cấu trúc khác biệt rõ rệt so với nhóm bài chuẩn."
        )
        return ("Bất thường", "pill-red", note)
    if prim["cluster_id"] == 1:
        note = (
            "Đặc trưng hình ảnh gần nhóm bài tự nhiên."
            if image_only
            else "Nhịp điệu câu linh hoạt, tự nhiên."
        )
        return ("Tự làm", "pill-green", note)
    if prim["cluster_id"] == 0:
        note = (
            "Đặc trưng hình ảnh gần cụm bài có tỷ lệ nội dung AI cao."
            if image_only
            else "Cấu trúc câu đều và mật độ cụm từ nối gần cụm thiên về AI."
        )
        return ("Thiên về AI", "pill-red", note)
    note = (
        "Đặc trưng hình ảnh nằm trong vùng trung tính pha trộn."
        if image_only
        else "Có đan xen cấu trúc câu đều và cụm từ nối khuôn mẫu."
    )
    return ("Hỗn hợp", "pill-amber", note)


def stat_card_assessments(stats):
    b = stats["burstiness"]
    c = stats["ai_connector_density"]
    t = stats["ttr"]
    sl = stats["avg_sent_len"]

    b_note, b_col = ("Nhịp câu quá đều", "#CF222E") if b < 4.5 else (("Nhịp câu tương đối đều", "#9A6700") if b < 9.0 else ("Biến thiên câu tự nhiên", "#1A7F37"))
    c_note, c_col = ("Cao, nhiều cụm chuyển tiếp", "#CF222E") if c >= 0.025 else (("Trung bình", "#9A6700") if c >= 0.012 else ("Thấp, ít từ chuyển tiếp", "#656D76"))
    t_note, t_col = ("Từ vựng lặp nhiều", "#CF222E") if t < 0.38 else (("Từ vựng thông thường", "#656D76") if t < 0.65 else ("Từ vựng đa dạng", "#1A7F37"))
    s_note, s_col = ("Câu ngắn, đơn giản", "#656D76") if sl < 14.0 else (("Độ dài câu cân đối", "#656D76") if sl <= 28.0 else ("Câu dài, cấu trúc phức", "#9A6700"))

    return [
        ("Burstiness", f"{b:.2f}", b_note, b_col),
        ("Mật độ từ nối", f"{c:.3f}", c_note, c_col),
        ("Đa dạng từ (TTR)", f"{t:.2f}", t_note, t_col),
        ("Độ dài câu TB", f"{sl:.1f} từ", s_note, s_col),
    ]


def reset_to_new_sample(focus_target="text"):
    # Xoa sach ket qua va widget cu de tranh ket du lieu khi chuyen trang thai
    st.session_state["analysis"] = None
    st.session_state["input_text_area"] = ""
    st.session_state["uploader_ver"] = st.session_state.get("uploader_ver", 0) + 1
    st.session_state["active_tab"] = "tab1"
    st.session_state["input_focus_target"] = focus_target


def switch_to_tab(tab_key):
    st.session_state["active_tab"] = tab_key


def open_tab2_mode(mode_key):
    st.session_state["tab2_mode"] = mode_key
    st.session_state["active_tab"] = "tab2"


def render_sidebar():
    active_tab = st.session_state["active_tab"]
    cur_mode = st.session_state.get("tab2_mode", "overview")

    with st.sidebar:
        st.markdown("<div class='sb-section-label'>CHẾ ĐỘ PHÂN TÍCH</div>", unsafe_allow_html=True)
        st.button(
            "**Quy trình tổng hợp**\n\nChạy cả 6 thuật toán",
            type="primary" if (active_tab == "tab2" and cur_mode == "overview") else "secondary",
            width="stretch",
            key="sb_nav_overview",
            on_click=open_tab2_mode,
            args=("overview",),
        )

        st.markdown("<hr class='sb-divider'/>", unsafe_allow_html=True)
        st.markdown("<div class='sb-section-label'>CHI TIẾT THUẬT TOÁN</div>", unsafe_allow_html=True)
        algo_items = [
            ("dt", "Decision Tree", "Cây quyết định"),
            ("rf", "Random Forest", "Rừng ngẫu nhiên"),
            ("ridge", "Ridge Regression", "Hồi quy tuyến tính"),
            ("svm", "SVM", "Máy vector hỗ trợ"),
            ("kmeans", "K-Means++", "Phân cụm tâm"),
            ("dbscan", "DBSCAN", "Phân cụm mật độ"),
        ]
        for key_id, title, sub in algo_items:
            st.button(
                f"**{title}**\n\n{sub}",
                type="primary" if (active_tab == "tab2" and cur_mode == key_id) else "secondary",
                width="stretch",
                key=f"sb_nav_{key_id}",
                on_click=open_tab2_mode,
                args=(key_id,),
            )


def render_shared_header():
    active_tab = st.session_state["active_tab"]
    analysis = st.session_state.get("analysis")

    with st.container(key="top_underline_header"):
        c_tabs, c_right = st.columns([0.55, 0.45], vertical_alignment="bottom")

        with c_tabs:
            with st.container(key="underline_tabs_row", horizontal=True, gap="large"):
                st.button(
                    "Kiểm tra nội dung",
                    type="primary" if active_tab == "tab1" else "secondary",
                    key="nav_tab1",
                    on_click=switch_to_tab,
                    args=("tab1",),
                )
                st.button(
                    "Phân tích 6 thuật toán",
                    type="primary" if active_tab == "tab2" else "secondary",
                    key="nav_tab2",
                    on_click=switch_to_tab,
                    args=("tab2",),
                )

        with c_right:
            with st.container(
                key="header_meta_row",
                horizontal=True,
                horizontal_alignment="right",
                vertical_alignment="center",
                gap="small",
            ):
                if analysis is None:
                    # Trang thai chua phan tich: chi hien badge trang thai va avatar tron nho
                    st.markdown(
                        "<div class='header-wait-wrap'>"
                        f"<span class='header-wait-badge'>{SVG_INFO_MINI}<span>Chưa có mẫu phân tích</span></span>"
                        f"<span class='header-avatar-btn' aria-hidden='true'>{SVG_AVATAR}</span>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    # Trang thai da co ket qua: 2 nut icon quay ve nhap van ban hoac tai file moi
                    st.button(
                        "Văn bản nhập trực tiếp",
                        key="btn_direct_text",
                        on_click=reset_to_new_sample,
                        args=("text",),
                    )
                    st.button(
                        "Tải file mới",
                        key="btn_upload_new",
                        on_click=reset_to_new_sample,
                        args=("file",),
                    )


def render_tab1(preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data):
    analysis = st.session_state.get("analysis")
    col_ratios = [2.25, 1.0] if analysis is None else [1.95, 1.0]
    col_l, col_r = st.columns(col_ratios, gap="large")

    # ---------------- COT TRAI (~70% NHAP LIEU / ~66% KET QUA) ----------------
    with col_l:
        if analysis is None:
            st.markdown(
                f"<div class='input-title-row'>{SVG_DOC_TITLE}<span>Nhập văn bản hoặc tải tệp báo cáo để kiểm tra</span></div>",
                unsafe_allow_html=True,
            )

            with st.container(key="input_textarea_box"):
                pasted = st.text_area(
                    "Văn bản tiếng Việt",
                    key="input_text_area",
                    height=300,
                    label_visibility="collapsed",
                    placeholder="Dán văn bản tiếng Việt vào đây, hoặc kéo thả tệp .docx, .pdf, .txt và hình ảnh ở bên dưới...",
                )
                w_cnt = len(pasted.split()) if pasted.strip() else 0
                s_cnt = len(split_sentences_vi(pasted)) if pasted.strip() else 0
                st.markdown(
                    f"<div id='live_text_counter' class='ta-live-counter'>{w_cnt} từ • {s_cnt} câu</div>",
                    unsafe_allow_html=True,
                )

            up_ver = st.session_state.get("uploader_ver", 0)
            with st.container(key="input_dropzone"):
                uploaded_files = st.file_uploader(
                    "Tải tệp (.docx, .pdf, .txt) hoặc hình ảnh (.png, .jpg, .webp)",
                    type=["docx", "pdf", "txt", "png", "jpg", "jpeg", "webp"],
                    accept_multiple_files=True,
                    label_visibility="collapsed",
                    key=f"main_uploader_{up_ver}",
                )

            b_info, b_run = st.columns([0.74, 0.26], vertical_alignment="center")
            b_info.markdown(
                "<div class='input-footer-info'>"
                f"{SVG_INFO_MINI}"
                f"<span><span id='live_footer_words'>{w_cnt} từ</span> • Hỗ trợ DOCX, PDF, TXT và ảnh PNG/JPG/WEBP</span>"
                "</div>",
                unsafe_allow_html=True,
            )

            # Cap nhat bo dem tu/cau theo thoi gian thuc khi go (khong can cho Ctrl+Enter)
            focus_target = st.session_state.pop("input_focus_target", None)
            focus_js = ""
            if focus_target == "text":
                focus_js = "if (ta) { setTimeout(() => ta.focus(), 60); }"
            elif focus_target == "file":
                focus_js = "const dz = document.querySelector('.st-key-input_dropzone [data-testid=\"stFileUploaderDropzone\"]'); if (dz) { dz.scrollIntoView({behavior:'smooth', block:'center'}); }"
            st.html(
                f"""
                <script>
                (function() {{
                    const ta = document.querySelector('.st-key-input_textarea_box textarea');
                    const boxCnt = document.getElementById('live_text_counter');
                    const footCnt = document.getElementById('live_footer_words');
                    function refreshCount() {{
                        if (!ta) return;
                        const txt = ta.value.trim();
                        const words = txt ? txt.split(/\\s+/).length : 0;
                        const cleaned = txt
                            .replace(/\\.\\.\\./g, '<ELL>')
                            .replace(/(\\d)\\.(\\d)/g, '$1<DOT>$2')
                            .replace(/\\b(TP|ThS|TS|PGS|GS|Mr|Mrs|Ms|Dr|St|No|v\\.v|etc)\\./gi, '$1<DOT>');
                        const sents = cleaned ? cleaned.split(/(?<=[.!?…])\\s+|\\n+/).filter(s => s.trim().length > 0).length : 0;
                        if (boxCnt) boxCnt.textContent = words + ' từ • ' + sents + ' câu';
                        if (footCnt) footCnt.textContent = words + ' từ';
                    }}
                    if (ta && !ta.dataset.liveCounterBound) {{
                        ta.dataset.liveCounterBound = '1';
                        ta.addEventListener('input', refreshCount);
                    }}
                    refreshCount();
                    {focus_js}
                }})();
                </script>
                """,
                unsafe_allow_javascript=True,
            )

            if b_run.button("Phân tích", type="primary", width="stretch", key="btn_analyze"):
                doc_files = [f for f in (uploaded_files or []) if f.name.lower().endswith(DOC_EXTS)]
                img_files = [f for f in (uploaded_files or []) if f.name.lower().endswith(IMAGE_EXTS)]

                raw_text, valid_images, image_names, skipped_small, source_name = "", [], [], 0, ""
                parse_err = None
                if doc_files:
                    if len(doc_files) > 1:
                        st.info(f"Đang phân tích tệp tài liệu đầu tiên ({doc_files[0].name}); các tệp tài liệu còn lại không gộp chung.")
                    df = doc_files[0]
                    source_name = df.name
                    fb = df.getvalue()
                    lname = df.name.lower()
                    try:
                        if lname.endswith(".docx"):
                            raw_text, doc_imgs, doc_sk = parse_docx_bytes(fb)
                        elif lname.endswith(".pdf"):
                            raw_text, doc_imgs, doc_sk = parse_pdf_bytes(fb)
                        else:
                            raw_text, doc_imgs, doc_sk = parse_txt_bytes(fb), [], 0
                    except Exception as exc:
                        parse_err = f"Không đọc được tệp {df.name}: {exc}"
                        raw_text, doc_imgs, doc_sk = "", [], 0
                    valid_images = list(doc_imgs)
                    image_names = [f"Ảnh {i + 1}" for i in range(len(doc_imgs))]
                    skipped_small = doc_sk
                    if img_files and not parse_err:
                        ex_im, ex_nm, sm_nm, bad_nm = parse_uploaded_images(img_files)
                        if bad_nm:
                            st.warning("Không đọc được tệp ảnh: " + ", ".join(bad_nm[:3]))
                        valid_images.extend(ex_im)
                        image_names.extend(ex_nm)
                        skipped_small += len(sm_nm)
                elif img_files:
                    valid_images, image_names, sm_nm, bad_nm = parse_uploaded_images(img_files)
                    skipped_small = len(sm_nm)
                    if bad_nm:
                        st.warning("Không đọc được tệp ảnh: " + ", ".join(bad_nm[:3]))
                    if pasted.strip():
                        raw_text = pasted.strip()
                        source_name = f"Văn bản + {len(valid_images)} ảnh"
                    elif valid_images:
                        source_name = image_names[0] if len(image_names) == 1 else f"{len(image_names)} hình ảnh tải lên"
                elif pasted.strip():
                    raw_text = pasted.strip()
                    source_name = "Văn bản nhập trực tiếp"

                if parse_err:
                    st.error(parse_err)
                elif not raw_text.strip() and not valid_images:
                    st.warning("Vui lòng dán văn bản hoặc tải tệp hợp lệ trước khi bấm Phân tích.")
                else:
                    with st.spinner("Đang phân tích nội dung..."):
                        st.session_state["analysis"] = run_full_analysis(
                            raw_text, valid_images, image_names, skipped_small, source_name,
                            preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data,
                        )
                    st.rerun()
        else:
            # 1. The Phan bo theo tung cau (mau tren thanh khop 100% chu thich va chi ve phan > 0%)
            if analysis["has_text"]:
                n_low, n_mix, n_ai = analysis["sent_counts"]
                n_tot = max(n_low + n_mix + n_ai, 1)
                n_words = len(analysis["clean_text"].split())
                p_low = n_low / n_tot * 100.0
                p_mix = n_mix / n_tot * 100.0
                p_ai = n_ai / n_tot * 100.0

                segs = []
                if n_low > 0:
                    segs.append(f"<div style='width:{p_low:.2f}%;background:#1A7F37;'></div>")
                if n_mix > 0:
                    segs.append(f"<div style='width:{p_mix:.2f}%;background:#EAB308;'></div>")
                if n_ai > 0:
                    segs.append(f"<div style='width:{p_ai:.2f}%;background:#CF222E;'></div>")

                st.markdown(
                    "<div class='gh-card'>"
                    "<div class='bd-head'>"
                    "<span class='bd-title'>Phân bổ theo từng câu</span>"
                    f"<span class='bd-meta'>{n_words} từ · {n_tot} câu</span>"
                    "</div>"
                    "<div class='bd-bar'>" + "".join(segs) + "</div>"
                    "<div class='bd-legend'>"
                    f"<span><span class='bd-dot' style='background:#1A7F37;'></span>Người viết: {p_low:.0f}% ({n_low} câu)</span>"
                    f"<span><span class='bd-dot' style='background:#EAB308;'></span>Trộn lẫn: {p_mix:.0f}% ({n_mix} câu)</span>"
                    f"<span><span class='bd-dot' style='background:#CF222E;'></span>Nghi vấn AI: {p_ai:.0f}% ({n_ai} câu)</span>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )

                # 2. Cong tac Highlight + 3. Khung van ban cuon doc noi bo (460px)
                show_hl = st.toggle("Highlight câu nghi vấn", value=True, key="toggle_highlight")
                st.markdown(
                    render_document_html(analysis["sentences_info"], show_highlight=show_hl),
                    unsafe_allow_html=True,
                )

                # 4. Dac trung van ban chinh (4 the ngang)
                stats_map = dict(zip(TEXT_STAT_NAMES, analysis["raw_stats"].tolist()))
                cards4 = stat_card_assessments(stats_map)
                cards4_html = "".join(
                    "<div class='stat4-card'>"
                    f"<div class='stat4-name'>{name}</div>"
                    f"<div class='stat4-val'>{val}</div>"
                    f"<div class='stat4-note' style='color:{col};'>{note}</div>"
                    "</div>"
                    for name, val, note, col in cards4
                )
                st.markdown(
                    "<div class='gh-kicker'>ĐẶC TRƯNG VĂN BẢN CHÍNH</div>"
                    f"<div class='stat4-grid'>{cards4_html}</div>",
                    unsafe_allow_html=True,
                )

                # 5. Chi tiet phan tich tung cau + bo loc nhanh + bang cuon 340px
                st.markdown("<div class='gh-kicker'>CHI TIẾT PHÂN TÍCH TỪNG CÂU</div>", unsafe_allow_html=True)
                sent_filter = st.segmented_control(
                    "Lọc câu",
                    options=["Tất cả", "Nghi vấn AI", "Trộn lẫn", "Người viết"],
                    default="Tất cả",
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="sent_filter",
                )
                cat_map = {"Nghi vấn AI": "ai", "Trộn lẫn": "mix", "Người viết": "human"}
                rows = analysis["flat_sentences"]
                if sent_filter != "Tất cả":
                    rows = [r for r in rows if r["cat"] == cat_map[sent_filter]]

                if rows:
                    row_html = []
                    for r in rows:
                        if r["cat"] == "ai":
                            badge = "<span class='pill pill-red' style='padding:2px 8px;font-size:0.74rem;'>Nghi vấn AI</span>"
                        elif r["cat"] == "mix":
                            badge = "<span class='pill pill-amber' style='padding:2px 8px;font-size:0.74rem;'>Trộn lẫn</span>"
                        else:
                            badge = "<span class='pill pill-green' style='padding:2px 8px;font-size:0.74rem;'>Người viết</span>"
                        row_html.append(
                            "<tr>"
                            f"<td style='width:46px;color:#656D76;'>{r['stt']}</td>"
                            f"<td>{html.escape(r['text'])}</td>"
                            f"<td style='white-space:nowrap;color:#656D76;'>{r['n_words']} từ</td>"
                            f"<td style='white-space:nowrap;font-weight:700;font-variant-numeric:tabular-nums;'>{r['pct_exact']:.1f}%</td>"
                            f"<td style='white-space:nowrap;'>{badge}</td>"
                            "</tr>"
                        )
                    st.markdown(
                        "<div class='sent-tbl-wrap'>"
                        "<table class='gh-table'>"
                        "<thead><tr><th>STT</th><th>Nội dung câu</th><th>Độ dài</th><th>Xác suất AI</th><th>Đánh giá</th></tr></thead>"
                        "<tbody>" + "".join(row_html) + "</tbody>"
                        "</table></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        "<div class='gh-card' style='color:#656D76;font-size:0.84rem;margin-top:0.4rem;'>"
                        "Không có câu nào thuộc nhóm lọc đang chọn."
                        "</div>",
                        unsafe_allow_html=True,
                    )

            # Luoi anh trich xuat hoac khung anh phong to (che do chi kiem tra hinh anh)
            if analysis["has_image"] == 1:
                shown = analysis["valid_images"][:8]
                if analysis["image_only"]:
                    st.markdown(
                        f"<div class='gh-kicker' style='margin-top:0;'>HÌNH ẢNH KIỂM TRA ({len(analysis['valid_images'])} ẢNH)</div>",
                        unsafe_allow_html=True,
                    )
                    if len(shown) == 1:
                        with st.container(key="tab1_hero_single"):
                            im = shown[0]
                            sc_info = analysis["per_img_scores"][0]
                            lbl = "Nghi vấn AI" if sc_info["is_ai"] else "Thật"
                            p_cls = "pill-red" if sc_info["is_ai"] else "pill-green"
                            nm = analysis["image_names"][0] if analysis["image_names"] else "Ảnh 1"
                            st.image(im, width="stretch")
                            st.markdown(
                                "<div class='thumb-cap'>"
                                f"<span class='thumb-name' title='{html.escape(nm)}'>{html.escape(nm)} ({im.size[0]}×{im.size[1]} px)</span>"
                                f"<span class='pill {p_cls}'>{lbl} · {sc_info['pct_ai']:.1f}% AI</span>"
                                "</div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        with st.container(key="tab1_hero_multi"):
                            cols = st.columns(2, gap="medium")
                            for idx, im in enumerate(shown):
                                sc_info = analysis["per_img_scores"][idx]
                                lbl = "Nghi vấn AI" if sc_info["is_ai"] else "Thật"
                                p_cls = "pill-red" if sc_info["is_ai"] else "pill-green"
                                nm = analysis["image_names"][idx] if idx < len(analysis["image_names"]) else f"Ảnh {idx + 1}"
                                with cols[idx % 2]:
                                    st.image(im, width="stretch")
                                    st.markdown(
                                        "<div class='thumb-cap'>"
                                        f"<span class='thumb-name' title='{html.escape(nm)}'>{html.escape(nm)}</span>"
                                        f"<span class='pill {p_cls}' style='padding:2px 9px;font-size:0.82rem;'>{lbl} · {sc_info['pct_ai']:.0f}%</span>"
                                        "</div>",
                                        unsafe_allow_html=True,
                                    )
                else:
                    st.markdown(
                        f"<div class='gh-kicker'>HÌNH ẢNH TRONG NỘI DUNG ({len(analysis['valid_images'])} ẢNH)</div>",
                        unsafe_allow_html=True,
                    )
                    with st.container(key="tab1_thumbs"):
                        cols = st.columns(2 if len(shown) <= 2 else 3, gap="medium")
                        for idx, im in enumerate(shown):
                            sc_info = analysis["per_img_scores"][idx]
                            lbl = "Nghi vấn AI" if sc_info["is_ai"] else "Thật"
                            p_cls = "pill-red" if sc_info["is_ai"] else "pill-green"
                            nm = analysis["image_names"][idx] if idx < len(analysis["image_names"]) else f"Ảnh {idx + 1}"
                            with cols[idx % len(cols)]:
                                st.image(im, width="stretch")
                                st.markdown(
                                    "<div class='thumb-cap'>"
                                    f"<span class='thumb-name' title='{html.escape(nm)}'>{html.escape(nm)}</span>"
                                    f"<span class='pill {p_cls}' style='padding:2px 8px;font-size:0.8rem;'>{lbl} · {sc_info['pct_ai']:.0f}%</span>"
                                    "</div>",
                                    unsafe_allow_html=True,
                                )
                if len(analysis["valid_images"]) > len(shown):
                    st.caption(f"Đang hiển thị {len(shown)} / {len(analysis['valid_images'])} ảnh hợp lệ đầu tiên.")

    # ---------------- COT PHAI (~30% CHO PHAN TICH / ~34% KET QUA) ----------------
    with col_r:
        with st.container(key="tab1_right_sticky"):
            if analysis is None:
                st.markdown(
                    "<div class='result-panel-top'>"
                    f"<div class='rp-kicker'>{SVG_RADAR}<span>Mức độ nghi vấn AI</span></div>"
                    "<div class='rp-score-row'>"
                    f"<div class='rp-score-left'>{SVG_SPINNER_RING}<span class='rp-score-big' style='color:#334155;'>--%</span></div>"
                    "<span class='pill pill-muted'>Chờ phân tích</span>"
                    "</div>"
                    "<div class='temp-wrap'><div class='temp-bar-wait'></div></div>"
                    "<div class='temp-axis'><span>0%</span><span>100%</span></div>"
                    "<div class='rp-branch-box'>"
                    f"<span class='rp-branch-item'>{SVG_MINI_DOC}<span>Văn bản: <strong>--</strong></span></span>"
                    f"<span class='rp-branch-item'>{SVG_MINI_IMG}<span>Hình ảnh: <strong>N/A</strong></span></span>"
                    "</div>"
                    "<div class='rp-section'>"
                    f"<div class='rp-kicker'>{SVG_TAG}<span>Dạng nghi vấn</span></div>"
                    "<span class='pill pill-muted'>Chưa có dữ liệu</span>"
                    "</div>"
                    "<div class='rp-section'>"
                    f"<div class='rp-kicker'>{SVG_PENCIL}<span>Phong cách bài nộp</span></div>"
                    "<div class='rp-info-box'>"
                    f"<span style='margin-top:2px;'>{SVG_INFO_MINI}</span>"
                    "<span>Nhập văn bản hoặc tải tệp ở cột trái rồi bấm <strong>Phân tích</strong>.</span>"
                    "</div>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )
            else:
                prim = analysis["primary"]
                six = analysis["six"]
                overall = prim["pct_ai_overall"]
                knob_pct = min(98.0, max(2.0, overall))
                lvl_txt, _, lvl_cls = ALERT_META[prim["alert_level"]]
                txt_str = "N/A" if prim["pct_ai_text"] is None else f"{prim['pct_ai_text']:.0f}%"
                img_str = "N/A" if prim["pct_ai_image"] is None else f"{prim['pct_ai_image']:.0f}%"

                trait_chips = []
                for key in config.TASK2_LABELS:
                    if prim["task2_flags"].get(key) == 1:
                        lbl_vi, p_cls = USER_TRAIT_MAP[key]
                        trait_chips.append(f"<span class='pill {p_cls}'>{lbl_vi}</span>")
                if not trait_chips:
                    trait_chips.append("<span class='pill pill-green'>Tự viết gốc</span>")

                style_lbl, style_cls, style_note = derive_submission_style(prim, six, image_only=analysis["image_only"])

                st.markdown(
                    "<div class='result-panel-top'>"
                    "<div class='rp-kicker'>Mức độ nghi vấn AI</div>"
                    "<div class='rp-score-row'>"
                    f"<span class='rp-score-big'>{overall:.0f}%</span>"
                    f"<span class='pill {lvl_cls}'>Mức {lvl_txt}</span>"
                    "</div>"
                    "<div class='temp-wrap'>"
                    "<div class='temp-bar'></div>"
                    f"<div class='temp-knob' style='left:{knob_pct:.1f}%;'></div>"
                    "</div>"
                    "<div class='temp-axis'><span>0%</span><span>100%</span></div>"
                    "<div class='rp-branch-box'>"
                    f"<span>Văn bản: <strong>{txt_str}</strong></span>"
                    f"<span>Hình ảnh: <strong>{img_str}</strong></span>"
                    "</div>"
                    "<div class='rp-section'>"
                    "<div class='rp-kicker'>Dạng nghi vấn</div>"
                    "<div class='pill-row'>" + "".join(trait_chips) + "</div>"
                    "</div>"
                    "<div class='rp-section'>"
                    "<div class='rp-kicker'>Phong cách bài nộp</div>"
                    f"<span class='pill {style_cls}'>{style_lbl}</span>"
                    f"<div style='font-size:0.94rem;color:#656D76;margin-top:0.55rem;line-height:1.52;'>{style_note}</div>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    "Xem chi tiết 6 thuật toán →",
                    type="primary",
                    width="stretch",
                    key="btn_goto_tab2",
                    on_click=switch_to_tab,
                    args=("tab2",),
                )


def render_hflow(steps):
    parts = []
    for idx, text in enumerate(steps):
        if idx > 0:
            parts.append("<div class='hflow-arrow'>&rarr;</div>")
        parts.append(
            "<div class='hflow-card'>"
            f"<span class='step-badge'>BƯỚC {idx + 1}</span>"
            f"<div class='hflow-text'>{html.escape(text)}</div>"
            "</div>"
        )
    st.markdown("<div class='hflow-row'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


def render_kpi4(items):
    html_cards = "".join(
        "<div class='kpi4-card'>"
        f"<div class='kpi4-label'>{label}</div>"
        f"<div class='kpi4-val'>{val}</div>"
        f"<div class='kpi4-sub'>{sub}</div>"
        "</div>"
        for label, val, sub in items
    )
    st.markdown(f"<div class='kpi4-row'>{html_cards}</div>", unsafe_allow_html=True)


def render_tab2_overview(analysis):
    prim = analysis["primary"]
    six = analysis["six"]
    stats = dict(zip(TEXT_STAT_NAMES, analysis["raw_stats"].tolist()))
    dt_d, rf_d, rg_d, sv_d = six["dt"], six["rf"], six["ridge"], six["svm"]
    km_d, db_d = six["kmeans"], six["dbscan"]

    cls_names = ["Thấp", "Trung bình", "Cao"]
    n_words = len(analysis["clean_text"].split()) if analysis["has_text"] else 0
    n_sents = sum(analysis["sent_counts"])
    n_imgs = len(analysis["valid_images"])

    burst_s = "N/A" if not analysis["has_text"] else f"{stats['burstiness']:.2f}"
    conn_s = "N/A" if not analysis["has_text"] else f"{stats['ai_connector_density']:.3f}"
    ttr_s = "N/A" if not analysis["has_text"] else f"{stats['ttr']:.2f}"
    sl_s = "N/A" if not analysis["has_text"] else f"{stats['avg_sent_len']:.1f}"
    img_s = "N/A" if prim["pct_ai_image"] is None else f"{prim['pct_ai_image']:.1f}%"

    overall = prim["pct_ai_overall"]
    lvl_txt, _, lvl_cls = ALERT_META[prim["alert_level"]]
    style_lbl, style_cls, _ = derive_submission_style(prim, six, image_only=analysis["image_only"])
    sv_sc = sv_d["scores"][sv_d["pred_cls"]]
    km_cid = km_d["cluster_id"]
    db_txt = "Ngoại lai (-1)" if db_d["is_outlier"] else f"Bình thường (Cụm {db_d['label']})"

    st.markdown(
        "<div class='t2-heading'>QUY TRÌNH XỬ LÝ TỔNG HỢP</div>"
        "<div class='t2-sub'>Tổng hợp suy luận trên dữ liệu mới</div>"
        # BUOC 1
        "<div class='pipe-card'>"
        "<div class='pipe-hdr'><span class='step-badge'>BƯỚC 1</span><span class='pipe-title'>Đầu vào</span></div>"
        "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:0.65rem;font-size:0.96rem;'>"
        f"<span>Nguồn: <strong>{html.escape(analysis['source_name'])}</strong></span>"
        f"<span class='pipe-chip'>Số từ: <strong>{n_words}</strong></span>"
        f"<span class='pipe-chip'>Số câu: <strong>{n_sents}</strong></span>"
        f"<span class='pipe-chip'>Số ảnh: <strong>{n_imgs}</strong></span>"
        "</div></div>"
        "<div class='pipe-arrow-v'>&darr;</div>"
        # BUOC 2
        "<div class='pipe-card'>"
        "<div class='pipe-hdr'><span class='step-badge'>BƯỚC 2</span><span class='pipe-title'>Trích xuất đặc trưng</span></div>"
        "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:0.55rem;font-size:0.96rem;'>"
        "<span>Đặc trưng đã trích xuất (chuẩn hóa StandardScaler 137D):</span>"
        f"<span class='pipe-chip'>Burstiness: <strong>{burst_s}</strong></span>"
        f"<span class='pipe-chip'>Từ nối: <strong>{conn_s}</strong></span>"
        f"<span class='pipe-chip'>TTR: <strong>{ttr_s}</strong></span>"
        f"<span class='pipe-chip'>Câu TB: <strong>{sl_s}</strong></span>"
        f"<span class='pipe-chip'>Ảnh: <strong>{img_s}</strong></span>"
        "</div></div>"
        "<div class='pipe-arrow-v'>&darr;</div>"
        # BUOC 3
        "<div class='pipe-card pipe-card-accent'>"
        "<div class='pipe-hdr'><span class='step-badge'>BƯỚC 3</span><span class='pipe-title'>Nhánh Có giám sát</span></div>"
        "<div class='pipe-grid2'>"
        f"<div>· Decision Tree &rarr; <strong>{cls_names[dt_d['pred_cls']]}</strong> ({max(dt_d['proba'])*100:.0f}%)</div>"
        f"<div>· Random Forest &rarr; <strong>{cls_names[rf_d['pred_cls']]}</strong> ({rf_d['pct_ai_overall']:.1f}% AI)</div>"
        f"<div>· Ridge Regression &rarr; <strong>{rg_d['clipped_y']:.1f}% AI</strong></div>"
        f"<div>· SVM &rarr; <strong>{cls_names[sv_d['pred_cls']]}</strong> (f(x) = {sv_sc:+.3f})</div>"
        "</div></div>"
        "<div class='pipe-arrow-v'>&darr;</div>"
        # BUOC 4
        "<div class='pipe-card pipe-card-accent'>"
        "<div class='pipe-hdr'><span class='step-badge'>BƯỚC 4</span><span class='pipe-title'>Nhánh Không giám sát</span></div>"
        "<div class='pipe-grid2'>"
        f"<div>· K-Means++ &rarr; <strong>{CLUSTER_NAMES[km_cid]}</strong> (d = {km_d['dists'][km_cid]:.2f})</div>"
        f"<div>· DBSCAN &rarr; <strong>{db_txt}</strong> (d_lõi = {db_d['nearest_core_dist']:.2f} vs ε = {db_d['eps']:.1f}, {db_d['n_neighbors_eps']} lân cận)</div>"
        "</div></div>"
        "<div class='pipe-arrow-v'>&darr;</div>"
        # BUOC 5
        "<div class='pipe-card pipe-card-final'>"
        "<div class='pipe-hdr'><span class='step-badge'>BƯỚC 5</span><span class='pipe-title'>Kết quả tổng hợp</span></div>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.9rem;'>"
        "<div style='display:flex;align-items:center;gap:0.8rem;'>"
        f"<span style='font-size:1.85rem;font-weight:800;color:#1F2328;font-variant-numeric:tabular-nums;'>{overall:.0f}% nghi vấn AI</span>"
        f"<span class='pill {lvl_cls}'>Mức {lvl_txt}</span>"
        "</div>"
        "<div style='display:flex;align-items:center;gap:0.6rem;font-size:0.96rem;color:#656D76;'>"
        f"<span>Phong cách bài nộp:</span><span class='pill {style_cls}'>{style_lbl}</span>"
        "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_tab2_algorithm(mode, analysis, best_models, ref_data):
    six = analysis["six"]
    cls_names = ["Thấp", "Trung bình", "Cao"]

    if mode == "dt":
        dt_d = six["dt"]
        leaf = dt_d["steps"][-1]
        st.markdown("<div class='t2-heading'>DECISION TREE</div><div class='t2-sub'>Chi tiết quá trình suy luận trên dữ liệu mới</div>", unsafe_allow_html=True)

        st.markdown("<div class='t2-sec-title'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_hflow(["Nhận vector 137 chiều", "Kiểm tra điều kiện if/else", f"Đi qua {len(dt_d['steps']) - 1} tầng nhánh", f"Chốt nút lá: {cls_names[dt_d['pred_cls']]}"])

        st.markdown("<div class='t2-sec-title'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        render_kpi4([
            ("Nhãn dự đoán", cls_names[dt_d["pred_cls"]], f"Tại nút lá #{leaf['node_id']}"),
            ("Độ tin cậy lá", f"{max(dt_d['proba'])*100:.1f}%", f"Từ {leaf['n_samples']} mẫu train"),
            ("Độ sâu đường đi", f"{len(dt_d['steps']) - 1} bước", "Từ nút gốc đến nút lá"),
            ("Phân bổ 3 lớp", f"{dt_d['proba'][0]*100:.0f} / {dt_d['proba'][1]*100:.0f} / {dt_d['proba'][2]*100:.0f}%", "Thấp / TB / Cao"),
        ])

        st.markdown("<div class='t2-sec-title'>3. Đường đi suy luận thực tế (Nút gốc &rarr; Nút lá)</div>", unsafe_allow_html=True)
        chain_rows = []
        for idx, stp in enumerate(dt_d["steps"]):
            if idx > 0:
                chain_rows.append("<div style='text-align:center;color:#656D76;font-size:0.85rem;padding:2px 0;'>&darr;</div>")
            if stp["is_leaf"]:
                chain_rows.append(
                    "<div class='dt-node-row dt-node-leaf'>"
                    f"<span>Nút lá #{stp['node_id']} &rarr; Dự đoán: {cls_names[stp['pred_cls']]}</span>"
                    f"<span class='pill pill-blue'>[ Nút lá: {cls_names[stp['pred_cls']]} · {max(stp['probs'])*100:.0f}% ]</span>"
                    "</div>"
                )
            else:
                tag = "Nút gốc" if idx == 0 else f"Nút #{stp['node_id']}"
                chain_rows.append(
                    "<div class='dt-node-row'>"
                    f"<span><strong>{tag}:</strong> {html.escape(stp['feature_name'])} {stp['op']} {stp['threshold']:.3f}</span>"
                    f"<span style='color:#656D76;font-variant-numeric:tabular-nums;'>Mẫu mới = <strong>{stp['value']:.3f}</strong></span>"
                    "</div>"
                )
        st.markdown("<div class='dt-chain'>" + "".join(chain_rows) + "</div>", unsafe_allow_html=True)

        st.markdown("<div class='t2-sec-title'>4. Sơ đồ trực quan (đường đi nút gốc &rarr; nút lá)</div>", unsafe_allow_html=True)
        fig = plot_decision_tree_path(dt_d)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif mode == "rf":
        rf_d = six["rf"]
        win_v = rf_d["vote_counts"][rf_d["pred_cls"]]
        st.markdown("<div class='t2-heading'>RANDOM FOREST</div><div class='t2-sub'>Chi tiết quá trình suy luận trên dữ liệu mới</div>", unsafe_allow_html=True)

        st.markdown("<div class='t2-sec-title'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_hflow(["Nhận vector đặc trưng", f"Chạy qua {rf_d['n_trees']} cây", "Soft Voting (TB xác suất)", "Xuất kết quả"])

        st.markdown("<div class='t2-sec-title'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        render_kpi4([
            ("Nhãn dự đoán", cls_names[rf_d["pred_cls"]], f"Soft Voting ({rf_d['proba'][rf_d['pred_cls']]*100:.1f}%)"),
            ("Tỷ lệ AI", f"{rf_d['pct_ai_overall']:.1f}%", "Rừng cây hồi quy (Task 1)"),
            (f"Phiếu cứng {cls_names[rf_d['pred_cls']].lower()}", f"{win_v} / {rf_d['n_trees']} cây", f"Chiếm {win_v/rf_d['n_trees']*100:.1f}% số cây"),
            ("Độ tin cậy", rf_d["stability"], "Theo mức đồng thuận cây"),
        ])
        rf2_chips = [
            f"<span class='pill {USER_TRAIT_MAP[k][1]}'>{USER_TRAIT_MAP[k][0]}</span>"
            for k in config.TASK2_LABELS
            if rf_d.get("task2_flags", {}).get(k) == 1
        ]
        if not rf2_chips:
            rf2_chips = ["<span class='pill pill-green'>Tự viết gốc</span>"]
        st.markdown(
            "<div class='gh-card' style='margin-top:0.65rem;padding:0.75rem 1rem;display:flex;flex-wrap:wrap;align-items:center;gap:0.6rem;'>"
            "<span style='font-size:0.88rem;color:#656D76;font-weight:600;'>Đối chứng RF Task 2 (ClassifierChain 200 cây):</span>"
            + "".join(rf2_chips)
            + "</div>",
            unsafe_allow_html=True,
        )

        st.markdown(f"<div class='t2-sec-title'>3. Đường đi suy luận thực tế (trích 3 / {rf_d['n_trees']} cây đại diện)</div>", unsafe_allow_html=True)
        tree_cards = []
        for idx_c, rt in enumerate(rf_d["rep_trees"]):
            v_name = cls_names[rt["vote_cls"]]
            is_win = rt["vote_cls"] == rf_d["pred_cls"]
            pill_cls = "pill-blue" if is_win else "pill-muted"
            leaf_style = "background:#DBEAFE;color:#0969DA;" if is_win else "background:#EAECEF;color:#1F2328;"
            cond_parts = []
            for stp in rt["steps"]:
                if not stp["is_leaf"]:
                    cond_parts.append(
                        f"<div class='rf3-cond'>{html.escape(stp['feature_name'])} = {stp['value']:.2f} {stp['op']} {stp['threshold']:.2f}</div>"
                        "<div class='rf3-arr'>&darr;</div>"
                    )
            tree_cards.append(
                "<div class='rf3-card'>"
                f"<div class='rf3-head'><span>Cây #{rt['tree_num']} (Phiếu:</span><span class='pill {pill_cls}' style='padding:1px 8px;font-size:0.75rem;'>{v_name}</span><span>)</span></div>"
                + "".join(cond_parts)
                + f"<div class='rf3-leaf' style='{leaf_style}'>[ Nút lá: {v_name} ]</div>"
                "</div>"
            )
        st.markdown("<div class='rf3-grid'>" + "".join(tree_cards) + "</div>", unsafe_allow_html=True)

        st.markdown(f"<div class='t2-sec-title'>4. Sơ đồ tổng hợp phiếu bầu ({rf_d['n_trees']} cây)</div>", unsafe_allow_html=True)
        view_fi = st.toggle("Xem Top 5 đặc trưng quan trọng nhất", value=False, key="rf_toggle_fi")
        fig = plot_random_forest_bars(rf_d, show_importance=view_fi)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif mode == "ridge":
        rg_d = six["ridge"]
        st.markdown("<div class='t2-heading'>RIDGE REGRESSION</div><div class='t2-sub'>Chi tiết quá trình suy luận trên dữ liệu mới</div>", unsafe_allow_html=True)

        st.markdown("<div class='t2-sec-title'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_hflow(["Chuẩn hóa vector x", "Nhân trọng số L2 (w^T x)", "Cộng hệ số chặn b", "Cắt ngưỡng [0, 100]%"])

        st.markdown("<div class='t2-sec-title'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        render_kpi4([
            ("Kết quả dự đoán", f"{rg_d['clipped_y']:.1f}%", rg_d["target_name"]),
            ("Hệ số chặn (b)", f"{rg_d['intercept']:.2f}", "Giá trị nền tập train"),
            ("Tổng đóng góp w^T x", f"{rg_d['wx_sum']:+.2f}", "Tổng trên 137 đặc trưng"),
            ("Giá trị thô y_hat", f"{rg_d['raw_y']:.2f}", "Trước khi giới hạn [0, 100]"),
        ])

        st.markdown("<div class='t2-sec-title'>3. Đường đi suy luận thực tế (thay số w_i · x_i + b = y_hat)</div>", unsafe_allow_html=True)
        rows_html = "".join(
            "<tr>"
            f"<td><strong>{html.escape(r['name'])}</strong></td>"
            f"<td style='text-align:right;font-variant-numeric:tabular-nums;'>{r['x_val']:+.3f}</td>"
            f"<td style='text-align:right;font-variant-numeric:tabular-nums;'>{r['w_val']:+.3f}</td>"
            f"<td style='text-align:right;font-weight:700;color:{'#0969DA' if r['contrib'] >= 0 else '#656D76'};font-variant-numeric:tabular-nums;'>{r['contrib']:+.2f}</td>"
            "</tr>"
            for r in rg_d["table_rows"]
        )
        rows_html += (
            "<tr style='background:#F6F8FA;font-weight:700;'>"
            "<td>Tổng hợp 137 đặc trưng + b</td>"
            f"<td colspan='2' style='text-align:right;color:#656D76;'>w^T x ({rg_d['wx_sum']:+.2f}) + b ({rg_d['intercept']:.2f}) = {rg_d['raw_y']:.2f}</td>"
            f"<td style='text-align:right;color:#0969DA;'>{rg_d['clipped_y']:.1f}%</td>"
            "</tr>"
        )
        st.markdown(
            "<div style='border:1px solid #D0D7DE;border-radius:10px;overflow:hidden;'>"
            "<table class='gh-table'>"
            "<thead><tr><th>Top đặc trưng đóng góp mạnh</th><th style='text-align:right;'>x_i (chuẩn hóa)</th><th style='text-align:right;'>Trọng số w_i</th><th style='text-align:right;'>Đóng góp w_i · x_i</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='t2-sec-title'>4. Sơ đồ trực quan (mức đóng góp tăng / giảm)</div>", unsafe_allow_html=True)
        fig = plot_ridge_contributions(rg_d)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif mode == "svm":
        sv_d = six["svm"]
        st.markdown("<div class='t2-heading'>SVM (LINEARSVC)</div><div class='t2-sub'>Chi tiết quá trình suy luận trên dữ liệu mới</div>", unsafe_allow_html=True)

        st.markdown("<div class='t2-sec-title'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_hflow(["Nhận vector chuẩn hóa", "Tính f_k(x) = w_k^T x + b_k", "Xét dấu & đo lề d = f/||w||", f"Chốt lớp: {cls_names[sv_d['pred_cls']]}"])

        st.markdown("<div class='t2-sec-title'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        render_kpi4([
            ("Lớp dự đoán", cls_names[sv_d["pred_cls"]], "argmax f_k(x)"),
            ("Hàm quyết định f(x)", f"{sv_d['scores'][sv_d['pred_cls']]:+.3f}", "Dương (>0) là vượt ranh giới"),
            ("Khoảng cách siêu phẳng", f"{sv_d['signed_dist']:+.3f}", "d = f(x) / ||w||"),
            ("Độ rộng lề 1 / ||w||", f"{1.0/sv_d['w_norm']:.3f}", f"||w|| = {sv_d['w_norm']:.3f}"),
        ])

        st.markdown("<div class='t2-sec-title'>3. Đường đi suy luận thực tế (thay số vào hàm quyết định f(x))</div>", unsafe_allow_html=True)
        s_rows = []
        for cid in range(3):
            fx = sv_d["scores"][cid]
            sign_txt = "> 0 (Cùng phía lớp)" if fx > 0 else "< 0 (Khác phía lớp)"
            status_cell = "<span class='pill pill-blue'>[ Lớp thắng ]</span>" if cid == sv_d["pred_cls"] else "—"
            s_rows.append(
                "<tr>"
                f"<td><strong>Lớp {cls_names[cid]}</strong></td>"
                f"<td style='font-variant-numeric:tabular-nums;'>f(x) = <strong>{fx:+.3f}</strong> (b = {sv_d['intercepts'][cid]:+.2f})</td>"
                f"<td>{sign_txt}</td>"
                f"<td style='font-variant-numeric:tabular-nums;'>d = {sv_d['dists'][cid]:+.3f}</td>"
                f"<td>{status_cell}</td>"
                "</tr>"
            )
        st.markdown(
            "<div style='border:1px solid #D0D7DE;border-radius:10px;overflow:hidden;'>"
            "<table class='gh-table'>"
            "<thead><tr><th>Siêu phẳng lớp</th><th>Giá trị f(x)</th><th>Xét dấu</th><th>Khoảng cách d</th><th>Kết luận</th></tr></thead>"
            "<tbody>" + "".join(s_rows) + "</tbody></table></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='t2-sec-title'>4. Sơ đồ trực quan (ranh giới quyết định, vùng lề &amp; mẫu mới)</div>", unsafe_allow_html=True)
        fig = plot_svm_margin_2d(best_models["task3"], sv_d, analysis["X_scaled"], ref_data)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif mode == "kmeans":
        km_d = six["kmeans"]
        c_win = km_d["cluster_id"]
        st.markdown("<div class='t2-heading'>K-MEANS++</div><div class='t2-sub'>Chi tiết quá trình suy luận trên dữ liệu mới</div>", unsafe_allow_html=True)

        st.markdown("<div class='t2-sec-title'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_hflow(["Nhận vector x (PCA 3D)", "Dùng 3 tâm cụm K++ đã lưu", "Tính khoảng cách Euclid", f"Gán vào Cụm {c_win}"])

        st.markdown("<div class='t2-sec-title'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        render_kpi4([
            ("Nhãn cụm", CLUSTER_NAMES[c_win], f"Tâm gần nhất: Cụm {c_win}"),
            ("Khoảng cách min", f"{km_d['dists'][c_win]:.2f}", "Trong không gian PCA(3)"),
            ("Tổng số cụm", "K = 3", "Khởi tạo K-Means++"),
            ("Khoảng cách kế tiếp", f"{sorted(km_d['dists'])[1]:.2f}", "Tâm gần thứ hai"),
        ])

        st.markdown("<div class='t2-sec-title'>3. Đường đi suy luận thực tế (tính khoảng cách Euclid đến các tâm)</div>", unsafe_allow_html=True)
        k_rows = []
        for cid in range(3):
            is_best = cid == c_win
            st_cell = "<span class='pill pill-blue'>[ Gần nhất ]</span>" if is_best else "—"
            k_rows.append(
                "<tr>"
                f"<td><strong>Tâm {CLUSTER_NAMES[cid]}</strong></td>"
                f"<td style='font-variant-numeric:tabular-nums;'>d(x, Cụm {cid}) = <strong>{km_d['dists'][cid]:.2f}</strong></td>"
                f"<td>{st_cell}</td>"
                "</tr>"
            )
        st.markdown(
            "<div style='border:1px solid #D0D7DE;border-radius:10px;overflow:hidden;'>"
            "<table class='gh-table'>"
            "<thead><tr><th>Tâm cụm</th><th>Khoảng cách Euclid d(x, C)</th><th>Trạng thái gán</th></tr></thead>"
            "<tbody>" + "".join(k_rows) + "</tbody></table></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='t2-sec-title'>4. Sơ đồ trực quan (phân cụm dữ liệu)</div>", unsafe_allow_html=True)
        fig = plot_kmeans_scatter(best_models["task4"], km_d, ref_data)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    else:
        db_d = six["dbscan"]
        st_lbl = "Ngoại lai (-1)" if db_d["is_outlier"] else "Bình thường"
        st.markdown("<div class='t2-heading'>DBSCAN</div><div class='t2-sub'>Chi tiết quá trình suy luận trên dữ liệu mới</div>", unsafe_allow_html=True)

        st.markdown("<div class='t2-sec-title'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_hflow(["Chiếu PCA 3 chiều", f"Tìm điểm lõi gần nhất (861 lõi)", f"So khoảng cách lõi d ≤ ε ({db_d['eps']:.1f})", f"Kết luận: {st_lbl}"])

        st.markdown("<div class='t2-sec-title'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        render_kpi4([
            ("Trạng thái mật độ", st_lbl, f"Nhãn DBSCAN: {db_d['label']}"),
            ("Khoảng cách lõi min", f"{db_d['nearest_core_dist']:.2f}", f"Ngưỡng bán kính ε = {db_d['eps']:.2f}"),
            ("Lân cận trong ε (3D)", f"{db_d['n_neighbors_eps']} điểm", f"Ngưỡng train MinPts = {db_d['min_pts']}"),
            ("Điểm nền lớp học", f"{len(db_d['z3_train'])} mẫu", "Tập huấn luyện chuẩn"),
        ])

        st.markdown("<div class='t2-sec-title'>3. Đường đi suy luận thực tế (5 điểm gần nhất so với bán kính ε)</div>", unsafe_allow_html=True)
        d_rows = []
        for item in db_d["nearest5"]:
            cmp_txt = f"≤ {db_d['eps']:.2f} (Trong ε)" if item["in_eps"] else f"> {db_d['eps']:.2f} (Ngoài ε)"
            chip = "<span class='pill pill-blue'>Lân cận hợp lệ</span>" if item["in_eps"] else "<span class='pill pill-muted'>Ngoài bán kính</span>"
            d_rows.append(
                "<tr>"
                f"<td><strong>{item['sample_id']}</strong></td>"
                f"<td style='font-variant-numeric:tabular-nums;'>d = <strong>{item['dist']:.3f}</strong></td>"
                f"<td>{cmp_txt}</td>"
                f"<td>{chip}</td>"
                "</tr>"
            )
        st.markdown(
            "<div style='border:1px solid #D0D7DE;border-radius:10px;overflow:hidden;'>"
            "<table class='gh-table'>"
            "<thead><tr><th>Điểm gần nhất</th><th>Khoảng cách d</th><th>So với ε</th><th>Trạng thái</th></tr></thead>"
            "<tbody>" + "".join(d_rows) + "</tbody></table></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='t2-sec-title'>4. Sơ đồ trực quan (vòng tròn bán kính ε quanh mẫu mới)</div>", unsafe_allow_html=True)
        fig = plot_dbscan_scatter(db_d)
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def render_tab2(best_models, ref_data):
    analysis = st.session_state.get("analysis")
    if analysis is None:
        st.info(
            "Chưa có mẫu nào được phân tích. Hãy quay lại tab «Kiểm tra nội dung» để nhập văn bản "
            "hoặc tải tệp, sau đó chuyển sang đây để xem quy trình tổng hợp và chi tiết 6 thuật toán."
        )
        return

    cur_mode = st.session_state.get("tab2_mode", "overview")
    if cur_mode == "overview":
        render_tab2_overview(analysis)
    else:
        render_tab2_algorithm(cur_mode, analysis, best_models, ref_data)


# ==============================================================================
# 6. Khoi chay ung dung chinh (Sidebar + Header chung + 2 Tab dong bo session_state)
# ==============================================================================
preprocessors, best_models, backbone, img_preprocess = load_artifacts()
extra_models = load_extra_models()
ref_data = load_reference_training_data()

if "analysis" not in st.session_state:
    st.session_state["analysis"] = None
if "uploader_ver" not in st.session_state:
    st.session_state["uploader_ver"] = 0
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "tab1"
if "tab2_mode" not in st.session_state:
    st.session_state["tab2_mode"] = "overview"

if st.session_state["active_tab"] == "tab2":
    render_sidebar()

render_shared_header()

if st.session_state["active_tab"] == "tab1":
    render_tab1(preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data)
    # Dat CSS an sidebar o cuoi trang de khong tao khoang trong 16px phia tren header Tab 1
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"],
        [data-testid="stHeader"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"] {
            display: none !important;
        }
        .st-key-top_underline_header {
            padding-left: 2.25rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    render_tab2(best_models, ref_data)
