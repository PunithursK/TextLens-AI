"""
Database compatibility shim for TextLens AI Text Detector.
Exposes all SQLite persistence functions, query APIs, and statistics at root module level.
"""

from database.db import *
from database.db import (
    init_db,
    save_analysis,
    get_all_analyses,
    get_analysis_by_id,
    delete_analysis,
    delete_all_analyses,
    clear_all_history,
    get_dashboard_statistics,
    get_stats,
    get_analysis_chunks,
    get_chunk_by_id,
    query_chunks,
    get_chunks_by_classification,
    clean_orphan_exports,
)
