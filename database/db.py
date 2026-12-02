"""
SQLite Database module for TextLens AI Text Detector.
Handles persistent analysis history, statistics, and record management.
Ensures connections are cleanly closed.
"""

import sqlite3
import os
import json
from datetime import datetime
from typing import List, Dict, Optional, Any, Union

DB_PATH = os.environ.get(
    "TEXTLENS_DB_PATH",
    os.path.join(os.path.dirname(__file__), "textlens.db"),
)


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes the database schema if not present and applies migrations."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    input_type TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    word_count INTEGER DEFAULT 0,
                    char_count INTEGER DEFAULT 0,
                    ai_percentage REAL DEFAULT 0.0,
                    human_percentage REAL DEFAULT 0.0,
                    uncertain_percentage REAL DEFAULT 0.0,
                    overall_prediction TEXT NOT NULL,
                    confidence REAL DEFAULT 0.0,
                    model_version TEXT NOT NULL,
                    passages_count INTEGER DEFAULT 0,
                    similarity_percentage REAL DEFAULT 0.0,
                    similarity_grade TEXT DEFAULT 'A',
                    matched_sources_count INTEGER DEFAULT 0,
                    excluded_percentage REAL DEFAULT 0.0,
                    ai_report_path TEXT,
                    similarity_report_path TEXT,
                    details_json TEXT
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON analyses(created_at DESC);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_analysis_id ON analyses(analysis_id);")

            # Check existing columns and run migrations if necessary
            cursor.execute("PRAGMA table_info(analyses);")
            existing_cols = {row["name"] for row in cursor.fetchall()}

            new_columns = [
                ("similarity_percentage", "REAL DEFAULT 0.0"),
                ("similarity_grade", "TEXT DEFAULT 'A'"),
                ("matched_sources_count", "INTEGER DEFAULT 0"),
                ("excluded_percentage", "REAL DEFAULT 0.0"),
                ("ai_report_path", "TEXT"),
                ("similarity_report_path", "TEXT")
            ]

            for col_name, col_def in new_columns:
                if col_name not in existing_cols:
                    try:
                        cursor.execute(f"ALTER TABLE analyses ADD COLUMN {col_name} {col_def};")
                    except Exception:
                        pass
    finally:
        conn.close()


def save_analysis(
    analysis_id: str,
    input_type: str,
    document_name: str,
    word_count: int,
    char_count: int,
    ai_percentage: float,
    human_percentage: float,
    uncertain_percentage: float,
    overall_prediction: str,
    confidence: float,
    model_version: str,
    passages_count: int,
    details: Optional[Dict[str, Any]] = None,
    similarity_percentage: float = 0.0,
    similarity_grade: str = "A",
    matched_sources_count: int = 0,
    excluded_percentage: float = 0.0,
    ai_report_path: Optional[str] = None,
    similarity_report_path: Optional[str] = None
) -> int:
    """Saves an analysis record with dual AI and similarity metrics into SQLite."""
    init_db()
    details_str = json.dumps(details) if details else "{}"
    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO analyses (
                    analysis_id, input_type, document_name, word_count, char_count,
                    ai_percentage, human_percentage, uncertain_percentage,
                    overall_prediction, confidence, model_version, passages_count,
                    similarity_percentage, similarity_grade, matched_sources_count,
                    excluded_percentage, ai_report_path, similarity_report_path, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                analysis_id, input_type, document_name, word_count, char_count,
                round(ai_percentage, 2), round(human_percentage, 2), round(uncertain_percentage, 2),
                overall_prediction, round(confidence, 2), model_version, passages_count,
                round(similarity_percentage, 2), similarity_grade, matched_sources_count,
                round(excluded_percentage, 2), ai_report_path, similarity_report_path, details_str
            ))
            return cursor.lastrowid
    finally:
        conn.close()


def get_all_analyses(limit: int = 50, offset: int = 0) -> List[Dict]:
    """Retrieves analysis history ordered by most recent."""
    init_db()
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, analysis_id, created_at, input_type, document_name,
                   word_count, char_count, ai_percentage, human_percentage,
                   uncertain_percentage, overall_prediction, confidence,
                   model_version, passages_count, similarity_percentage,
                   similarity_grade, matched_sources_count, excluded_percentage,
                   ai_report_path, similarity_report_path
            FROM analyses
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
        """, (limit, offset))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_analysis_by_id(analysis_id: str) -> Optional[Dict]:
    """Retrieves full details of a specific analysis."""
    init_db()
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM analyses WHERE analysis_id = ?
        """, (analysis_id,))
        row = cursor.fetchone()
        if not row:
            return None
        res = dict(row)
        if res.get('details_json'):
            try:
                res['details'] = json.loads(res['details_json'])
            except Exception:
                res['details'] = {}
        return res
    finally:
        conn.close()


def delete_analysis(analysis_id: Union[str, int]) -> bool:
    """Deletes an analysis record by analysis_id or numeric primary key id."""
    init_db()
    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.cursor()
            if isinstance(analysis_id, int) or (isinstance(analysis_id, str) and analysis_id.isdigit()):
                cursor.execute(
                    "DELETE FROM analyses WHERE id = ? OR analysis_id = ?",
                    (int(analysis_id), str(analysis_id))
                )
            else:
                cursor.execute(
                    "DELETE FROM analyses WHERE analysis_id = ?",
                    (str(analysis_id),)
                )
            return cursor.rowcount > 0
    finally:
        conn.close()


def delete_all_analyses() -> int:
    """Deletes all analysis records from the database."""
    init_db()
    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM analyses")
            return cursor.rowcount
    finally:
        conn.close()


# Backward-compatible alias for delete_all_analyses
clear_all_history = delete_all_analyses


def get_dashboard_statistics() -> Dict[str, Any]:
    """Computes aggregate dashboard statistics for both AI detection and similarity."""
    init_db()
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                COUNT(*) as total_analyses,
                COALESCE(SUM(word_count), 0) as total_words,
                COALESCE(AVG(ai_percentage), 0) as avg_ai_pct,
                COALESCE(AVG(human_percentage), 0) as avg_human_pct,
                COALESCE(AVG(similarity_percentage), 0) as avg_similarity_pct,
                COALESCE(SUM(matched_sources_count), 0) as total_matched_sources,
                SUM(CASE WHEN overall_prediction = 'AI-WRITTEN' THEN 1 ELSE 0 END) as ai_count,
                SUM(CASE WHEN overall_prediction = 'HUMAN-WRITTEN' THEN 1 ELSE 0 END) as human_count,
                SUM(CASE WHEN overall_prediction = 'UNCERTAIN' THEN 1 ELSE 0 END) as uncertain_count
            FROM analyses
        """)
        row = cursor.fetchone()
        stats = dict(row) if row else {
            "total_analyses": 0, "total_words": 0, "avg_ai_pct": 0,
            "avg_human_pct": 0, "avg_similarity_pct": 0, "total_matched_sources": 0,
            "ai_count": 0, "human_count": 0, "uncertain_count": 0
        }
        return stats
    finally:
        conn.close()


# Direct alias for get_dashboard_statistics
get_stats = get_dashboard_statistics


# -------------------------------------------------------------
# Chunk Queries
# -------------------------------------------------------------

def get_analysis_chunks(analysis_id: str) -> List[Dict[str, Any]]:
    """Retrieves all passage chunks associated with a specific analysis record."""
    rec = get_analysis_by_id(analysis_id)
    if not rec:
        return []
    details = rec.get("details", {})
    return details.get("chunks") or details.get("all_passages", [])


def get_chunk_by_id(analysis_id: str, chunk_id: int) -> Optional[Dict[str, Any]]:
    """Retrieves a single chunk by chunk_id within an analysis record."""
    chunks = get_analysis_chunks(analysis_id)
    for c in chunks:
        if c.get("chunk_id") == chunk_id:
            return c
    return None


def query_chunks(
    analysis_id: Optional[str] = None,
    classification: Optional[str] = None,
    min_ai_prob: Optional[float] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Queries passage chunks across records with optional filters:
    - analysis_id: filter to a single analysis record
    - classification: 'AI-WRITTEN', 'HUMAN-WRITTEN', 'UNCERTAIN'
    - min_ai_prob: minimum AI probability threshold (0.0 - 1.0)
    - limit: maximum number of chunk records to return
    """
    init_db()
    conn = get_db_connection()
    results = []
    try:
        cursor = conn.cursor()
        if analysis_id:
            cursor.execute(
                "SELECT analysis_id, document_name, details_json FROM analyses WHERE analysis_id = ?",
                (analysis_id,)
            )
        else:
            cursor.execute(
                "SELECT analysis_id, document_name, details_json FROM analyses ORDER BY created_at DESC LIMIT 50"
            )
        
        rows = cursor.fetchall()
        for row in rows:
            details_str = row["details_json"]
            if not details_str:
                continue
            try:
                details = json.loads(details_str)
            except Exception:
                continue
            
            chunks = details.get("chunks") or details.get("all_passages", [])
            for c in chunks:
                if classification and c.get("classification", "").upper() != classification.upper():
                    continue
                if min_ai_prob is not None and c.get("ai_probability", 0.0) < min_ai_prob:
                    continue
                
                chunk_record = dict(c)
                chunk_record["analysis_id"] = row["analysis_id"]
                chunk_record["document_name"] = row["document_name"]
                results.append(chunk_record)
                if len(results) >= limit:
                    return results
        return results
    finally:
        conn.close()


def get_chunks_by_classification(classification: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Convenience query for chunks by classification category."""
    return query_chunks(classification=classification, limit=limit)


def clean_orphan_exports(exports_folder: Optional[str] = None) -> int:
    """Removes all orphan export files from the exports folder."""
    if not exports_folder:
        exports_folder = os.path.join(os.path.dirname(__file__), "..", "uploads", "exports")
    deleted = 0
    if os.path.exists(exports_folder):
        for fn in os.listdir(exports_folder):
            fp = os.path.join(exports_folder, fn)
            if os.path.isfile(fp):
                try:
                    os.remove(fp)
                    deleted += 1
                except Exception:
                    pass
    return deleted
