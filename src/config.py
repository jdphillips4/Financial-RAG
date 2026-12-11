from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# One combined chunk file for every company (BM25 / FAISS / eval all read this one).
CHUNKS_PATH = PROCESSED_DATA_DIR / "chunks.json"

# --------------------------------------------------------------------------- #
# Companies in the study
#   cik          SEC Central Index Key (the code verifies the name on first download)
#   slug         folder name under data/raw and data/processed (NVIDIA keeps "nvidia"
#                so your already-downloaded files are reused)
#   fye_month    month the fiscal year nominally ends (see src/ingestion/fiscal.py)
#   units        default unit of the numbers in the financial-statement tables
#   fy_wanted    fiscal years whose 10-K gets downloaded
#   xbrl_fys     fiscal years used to auto-generate numeric questions
#   fb_name      company name as spelled in FinanceBench (None = not in FinanceBench)
#   in the 10-K "fiscal 2025" means the fiscal year that ENDS in calendar 2025.
# --------------------------------------------------------------------------- #
COMPANIES = {
    "NVDA": {"name": "NVIDIA Corporation", "short": "NVIDIA", "cik": "0001045810", "slug": "nvidia",
             "aliases": ["nvidia", "nvda"], "fye_month": 1, "units": "millions",
             "fy_wanted": [2022, 2023, 2024, 2025], "xbrl_fys": [2023, 2024, 2025], "fb_name": None,
             "fy_note": 'NVIDIA\'s fiscal year ends in late January ("fiscal 2025" ended January 26, 2025).'},
    "QCOM": {"name": "QUALCOMM Incorporated", "short": "Qualcomm", "cik": "0000804328", "slug": "qualcomm",
             "aliases": ["qualcomm", "qcom"], "fye_month": 9, "units": "millions",
             "fy_wanted": [2022, 2023, 2024, 2025], "xbrl_fys": [2023, 2024, 2025], "fb_name": None,
             "fy_note": 'Qualcomm\'s fiscal year ends in late September ("fiscal 2024" ended September 29, 2024).'},
    "AMD": {"name": "Advanced Micro Devices, Inc.", "short": "AMD", "cik": "0000002488", "slug": "amd",
            "aliases": ["amd", "advanced micro devices"], "fye_month": 12, "units": "millions",
            "fy_wanted": [2015, 2021, 2022, 2023], "xbrl_fys": [2021, 2022, 2023], "fb_name": "AMD",
            "fy_note": "AMD's fiscal year ends on the last Saturday of December."},
    "ADBE": {"name": "Adobe Inc.", "short": "Adobe", "cik": "0000796343", "slug": "adobe",
             "aliases": ["adobe", "adbe"], "fye_month": 11, "units": "thousands",
             "fy_wanted": [2015, 2016, 2017, 2021, 2022, 2023], "xbrl_fys": [2021, 2022, 2023], "fb_name": "Adobe",
             "fy_note": "Adobe's fiscal year ends on the Friday nearest November 30. Its statements are in thousands."},
    "MSFT": {"name": "Microsoft Corporation", "short": "Microsoft", "cik": "0000789019", "slug": "microsoft",
             "aliases": ["microsoft", "msft"], "fye_month": 6, "units": "millions",
             "fy_wanted": [2016, 2022, 2023, 2024], "xbrl_fys": [2022, 2023, 2024], "fb_name": "Microsoft",
             "fy_note": 'Microsoft\'s fiscal year ends June 30 ("fiscal 2023" ended June 30, 2023).'},
    "AMZN": {"name": "Amazon.com, Inc.", "short": "Amazon", "cik": "0001018724", "slug": "amazon",
             "aliases": ["amazon", "amzn"], "fye_month": 12, "units": "millions",
             "fy_wanted": [2017, 2019, 2022, 2023], "xbrl_fys": [2021, 2022, 2023], "fb_name": "Amazon",
             "fy_note": "Amazon's fiscal year ends December 31."},
}
DEFAULT_TICKERS = list(COMPANIES)


def raw_dir(ticker):
    return RAW_DATA_DIR / COMPANIES[ticker]["slug"]


def processed_dir(ticker):
    return PROCESSED_DATA_DIR / COMPANIES[ticker]["slug"]


# Backwards-compatible NVIDIA names (older scripts import these)
NVIDIA_CIK = COMPANIES["NVDA"]["cik"]
NVIDIA_TICKER = "NVDA"
NVIDIA_COMPANY = COMPANIES["NVDA"]["name"]
NVIDIA_RAW_DIR = raw_dir("NVDA")
NVIDIA_PROCESSED_DIR = processed_dir("NVDA")

# SEC. Put your real contact in .env as SEC_USER_AGENT="Your Name your.email@school.edu";
# the SEC asks for a contact in this header. Never commit it.
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "FinancialRAG-course-project research@example.com")

SEC_HEADERS = {
    "User-Agent": SEC_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
}

# Retrieval. MiniLM reads ~256 tokens, so ~180-word chunks. If you switch to
# BAAI/bge-small-en-v1.5 use CHUNK_SIZE=350 and the query prefix below.
CHUNK_SIZE = 180
CHUNK_OVERLAP = 30
TOP_K = 5

# Embedding model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", "")   # bge models: "Represent this sentence for searching relevant passages: "

# Optional cross-encoder for the *_rerank retrieval mode (downloaded on first use)
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Retrieval used by the agent's tools and rag_calc / rag_verified. The submitted results used "hybrid_fy";
# set AGENT_RETRIEVAL_MODE=hybrid_v2 to rerun them with the improved retriever.
AGENT_RETRIEVAL_MODE = os.getenv("AGENT_RETRIEVAL_MODE", "hybrid_fy")

# LLM
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
