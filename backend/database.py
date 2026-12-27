"""
KVKK Uyumlu Sıfır-PII & Sıfır-Ham-Ses SQLite Veri Katmanı.
Gerçek kimlik bilgisi (ad, soyad, TCKN, okul no) için veritabanında hiçbir sütun bulunmaz.
Ham ses verisi (BLOB/dosya yolu) için hiçbir sütun bulunmaz.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "sket_anonymous.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                anon_id TEXT PRIMARY KEY,
                grade_level TEXT NOT NULL DEFAULT '12',
                consent_given INTEGER NOT NULL DEFAULT 1,
                parent_consent_confirmed INTEGER NOT NULL DEFAULT 1,
                counselor_status TEXT NOT NULL DEFAULT 'Bekliyor',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                anon_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                modality TEXT NOT NULL,
                sanitized_text TEXT,
                pii_detected INTEGER NOT NULL DEFAULT 0,
                anxiety_score REAL NOT NULL,
                text_score REAL,
                audio_score REAL,
                risk_level INTEGER NOT NULL,
                risk_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                crisis_flag INTEGER NOT NULL DEFAULT 0,
                subdimensions_json TEXT NOT NULL,
                xai_json TEXT NOT NULL,
                acoustic_summary_json TEXT,
                raw_audio_stored INTEGER NOT NULL DEFAULT 0 CHECK (raw_audio_stored = 0),
                FOREIGN KEY (anon_id) REFERENCES students(anon_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS counselor_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                anon_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                note TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (anon_id) REFERENCES students(anon_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_entries_anon_date ON entries(anon_id, created_at);
            """
        )
        conn.commit()
    finally:
        conn.close()


def ensure_student(
    anon_id: str,
    grade_level: str = "12",
    consent_given: bool = True,
    parent_consent_confirmed: bool = True,
    db_path: Path = DB_PATH,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT OR IGNORE INTO students
            (anon_id, grade_level, consent_given, parent_consent_confirmed, counselor_status, created_at)
            VALUES (?, ?, ?, ?, 'Bekliyor', ?)
            """,
            (anon_id, str(grade_level), int(consent_given), int(parent_consent_confirmed), now),
        )
        conn.commit()
    finally:
        conn.close()


def save_entry(
    anon_id: str,
    grade_level: str,
    analysis: Dict[str, Any],
    created_at: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> int:
    ensure_student(anon_id=anon_id, grade_level=grade_level, db_path=db_path)
    ts = created_at or datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        acoustic_summary = None
        if analysis.get("acoustic_features"):
            af = analysis["acoustic_features"]
            acoustic_summary = json.dumps(
                {
                    "duration_sec": af.get("duration_sec"),
                    "pitch_mean_hz": af.get("pitch_mean_hz"),
                    "pitch_std_hz": af.get("pitch_std_hz"),
                    "pause_ratio": af.get("pause_ratio"),
                    "speech_rate_proxy": af.get("speech_rate_proxy"),
                    "pitch_jitter_proxy": af.get("pitch_jitter_proxy"),
                    "shimmer_proxy": af.get("shimmer_proxy"),
                    "indicators": analysis.get("acoustic_indicators", []),
                },
                ensure_ascii=False,
            )

        cur = conn.execute(
            """
            INSERT INTO entries (
                anon_id, created_at, modality, sanitized_text, pii_detected,
                anxiety_score, text_score, audio_score, risk_level, risk_label,
                confidence, crisis_flag, subdimensions_json, xai_json,
                acoustic_summary_json, raw_audio_stored
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                anon_id,
                ts,
                analysis["modality"],
                analysis.get("sanitized_text", ""),
                int(bool(analysis.get("pii_detected", False))),
                float(analysis["anxiety_score"]),
                analysis.get("text_score"),
                analysis.get("audio_score"),
                int(analysis["risk_level"]),
                str(analysis["risk_label"]),
                float(analysis["confidence"]),
                int(bool(analysis.get("crisis_flag", False))),
                json.dumps(analysis.get("subdimensions", {}), ensure_ascii=False),
                json.dumps(analysis.get("xai_terms", []), ensure_ascii=False),
                acoustic_summary,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def fetch_all_students_with_entries(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        students = conn.execute("SELECT * FROM students ORDER BY created_at DESC").fetchall()
        entries = conn.execute("SELECT * FROM entries ORDER BY created_at ASC").fetchall()
        actions = conn.execute("SELECT * FROM counselor_actions ORDER BY created_at DESC").fetchall()

        entries_by_student: Dict[str, List[Dict[str, Any]]] = {}
        for row in entries:
            d = dict(row)
            d["subdimensions"] = json.loads(d.pop("subdimensions_json") or "{}")
            d["xai_terms"] = json.loads(d.pop("xai_json") or "[]")
            d["acoustic_summary"] = json.loads(d.pop("acoustic_summary_json")) if d.get("acoustic_summary_json") else None
            d["pii_detected"] = bool(d["pii_detected"])
            d["crisis_flag"] = bool(d["crisis_flag"])
            d["raw_audio_stored"] = bool(d["raw_audio_stored"])
            entries_by_student.setdefault(d["anon_id"], []).append(d)

        actions_by_student: Dict[str, List[Dict[str, Any]]] = {}
        for row in actions:
            a = dict(row)
            actions_by_student.setdefault(a["anon_id"], []).append(a)

        out: List[Dict[str, Any]] = []
        for s in students:
            sd = dict(s)
            sd["entries"] = entries_by_student.get(sd["anon_id"], [])
            sd["actions"] = actions_by_student.get(sd["anon_id"], [])
            out.append(sd)
        return out
    finally:
        conn.close()


def fetch_student_detail(anon_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        s = conn.execute("SELECT * FROM students WHERE anon_id = ?", (anon_id,)).fetchone()
        if not s:
            return None
        entries = conn.execute(
            "SELECT * FROM entries WHERE anon_id = ? ORDER BY created_at ASC", (anon_id,)
        ).fetchall()
        actions = conn.execute(
            "SELECT * FROM counselor_actions WHERE anon_id = ? ORDER BY created_at DESC", (anon_id,)
        ).fetchall()

        parsed_entries = []
        for row in entries:
            d = dict(row)
            d["subdimensions"] = json.loads(d.pop("subdimensions_json") or "{}")
            d["xai_terms"] = json.loads(d.pop("xai_json") or "[]")
            d["acoustic_summary"] = json.loads(d.pop("acoustic_summary_json")) if d.get("acoustic_summary_json") else None
            d["pii_detected"] = bool(d["pii_detected"])
            d["crisis_flag"] = bool(d["crisis_flag"])
            d["raw_audio_stored"] = bool(d["raw_audio_stored"])
            parsed_entries.append(d)

        res = dict(s)
        res["entries"] = parsed_entries
        res["actions"] = [dict(a) for a in actions]
        return res
    finally:
        conn.close()


def add_counselor_action(
    anon_id: str,
    action_type: str,
    note: str = "",
    new_status: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO counselor_actions (anon_id, action_type, note, created_at) VALUES (?, ?, ?, ?)",
            (anon_id, action_type, note.strip(), now),
        )
        if new_status:
            conn.execute(
                "UPDATE students SET counselor_status = ? WHERE anon_id = ?",
                (new_status, anon_id),
            )
        conn.commit()
        return {"anon_id": anon_id, "action_type": action_type, "note": note.strip(), "created_at": now}
    finally:
        conn.close()


def delete_student_data(anon_id: str, db_path: Path = DB_PATH) -> bool:
    """KVKK Madde 7 (Silme Hakkı): Anonim koda ait tüm kayıtları kalıcı olarak siler."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute("DELETE FROM students WHERE anon_id = ?", (anon_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def clear_all_data(db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript("DELETE FROM counselor_actions; DELETE FROM entries; DELETE FROM students;")
        conn.commit()
    finally:
        conn.close()


def get_kvkk_db_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    conn = get_connection(db_path)
    try:
        n_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        n_entries = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
        n_pii_masked = conn.execute("SELECT COUNT(*) FROM entries WHERE pii_detected = 1").fetchone()[0]
        n_raw_audio = conn.execute("SELECT COUNT(*) FROM entries WHERE raw_audio_stored != 0").fetchone()[0]
        cols_students = [r[1] for r in conn.execute("PRAGMA table_info(students)").fetchall()]
        return {
            "total_anonymous_profiles": n_students,
            "total_entries": n_entries,
            "pii_auto_masked_entries": n_pii_masked,
            "raw_audio_files_stored": n_raw_audio,
            "identity_columns_in_schema": [c for c in cols_students if c in ("name", "surname", "tc", "phone", "email")],
            "students_schema_columns": cols_students,
        }
    finally:
        conn.close()
