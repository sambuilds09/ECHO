"""Idempotent database schema initialization and lightweight migrations.

Safe to run repeatedly on existing SQLite (data/echo.db) or PostgreSQL databases.
"""
from __future__ import annotations

import time
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from .db import Base


def _ensure_column(engine: Engine, table: str, column: str, ddl_type: str) -> None:
    insp = inspect(engine)
    if not insp.has_table(table):
        return
    existing = {c["name"] for c in insp.get_columns(table)}
    if column not in existing:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}"))


def run_migrations(engine: Engine) -> None:
    """Create any missing tables and apply backwards-compatible column upgrades."""
    Base.metadata.create_all(engine)

    # Legacy DBs created before cameras.mode existed
    _ensure_column(engine, "cameras", "mode", "VARCHAR DEFAULT 'demo'")

    # Historical Video Import & Isolated Video Memory columns
    _ensure_column(engine, "observations", "recording_id", "VARCHAR")
    _ensure_column(engine, "observations", "session_id", "VARCHAR")
    _ensure_column(engine, "observations", "video_offset_s", "FLOAT")
    _ensure_column(engine, "physical_objects", "recording_id", "VARCHAR")

    _ensure_column(engine, "video_recordings", "camera_name", "VARCHAR")
    _ensure_column(engine, "video_recordings", "zone_name", "VARCHAR")
    _ensure_column(engine, "video_recordings", "source_type", "VARCHAR DEFAULT 'live'")
    _ensure_column(engine, "video_recordings", "original_filename", "VARCHAR")
    _ensure_column(engine, "video_recordings", "file_size_bytes", "INTEGER")
    _ensure_column(engine, "video_recordings", "capture_ts", "FLOAT")
    _ensure_column(engine, "video_recordings", "capture_ts_source", "VARCHAR")
    _ensure_column(engine, "video_recordings", "import_ts", "FLOAT")
    _ensure_column(engine, "video_recordings", "processing_status", "VARCHAR DEFAULT 'ready'")
    _ensure_column(engine, "video_recordings", "processing_progress", "FLOAT DEFAULT 0.0")
    _ensure_column(engine, "video_recordings", "processing_fps", "FLOAT")
    _ensure_column(engine, "video_recordings", "processed_frames", "INTEGER DEFAULT 0")
    _ensure_column(engine, "video_recordings", "total_frames", "INTEGER DEFAULT 0")
    _ensure_column(engine, "video_recordings", "processing_error", "TEXT")
    _ensure_column(engine, "video_recordings", "analysis_summary", "TEXT")

    # Recover safely from server restart during background processing
    with engine.begin() as conn:
        conn.execute(text(
            "UPDATE video_recordings "
            "SET processing_status = 'interrupted', "
            "processing_error = 'Processing interrupted by server restart; re-run to complete.' "
            "WHERE processing_status IN ('queued', 'processing')"
        ))

    # Track applied schema marker
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version VARCHAR PRIMARY KEY, applied_at REAL NOT NULL)"
        ))
        for ver in (
            "2026_12_physical_world_memory_v1",
            "2026_12_person_video_memory_v1",
            "2026_12_historical_video_import_v1",
        ):
            conn.execute(text(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) "
                "VALUES (:v, :t)"
            ) if engine.dialect.name == "sqlite" else text(
                "INSERT INTO schema_migrations(version, applied_at) "
                "VALUES (:v, :t) ON CONFLICT (version) DO NOTHING"
            ), {"v": ver, "t": time.time()})
