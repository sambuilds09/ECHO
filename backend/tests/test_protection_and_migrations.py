"""Unit tests for schema migrations, visibility checks, confidence gates,
monitoring modes (PROTECTED/TRACK_ONLY/IGNORE), and graph rebuild."""
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_migprot_")
os.environ["ECHO_DATA_DIR"] = _tmp
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import pytest
from sqlalchemy import create_engine, inspect

from app.db import SessionLocal
from app.migrations import run_migrations
from app.services import graph_service, memory_service, protection_service


def test_migrations_upgrade_legacy_sqlite_and_idempotent():
    legacy_db = Path(_tmp) / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute("CREATE TABLE cameras (camera_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL)")
    conn.execute("INSERT INTO cameras VALUES ('c_old', 'Old Cam')")
    conn.commit()
    conn.close()

    eng = create_engine(f"sqlite:///{legacy_db}", connect_args={"check_same_thread": False})
    run_migrations(eng)
    run_migrations(eng)  # idempotent second run

    insp = inspect(eng)
    cam_cols = {c["name"] for c in insp.get_columns("cameras")}
    assert "mode" in cam_cols
    for tbl in ("zones", "observations", "baselines", "baseline_objects",
                "physical_objects", "protection_alerts", "graph_nodes", "graph_edges"):
        assert insp.has_table(tbl)
    eng.dispose()


def test_protection_modes_visibility_and_conf_gate():
    from app.db import engine
    run_migrations(engine)
    db = SessionLocal()
    try:
        t0 = time.time() - 300.0
        # Register 3 objects: PROTECTED, TRACK_ONLY, IGNORE
        p_obj = protection_service.upsert_physical_object(db, {
            "object_class": "laptop", "color": "black", "camera_id": "cam_prot",
            "expected_zone": "desk", "monitoring_mode": "PROTECTED",
            "missing_confirm_s": 10.0, "min_frames_confirm": 2,
            "conf_threshold": 0.65, "cooldown_s": 30.0,
        })
        t_obj = protection_service.upsert_physical_object(db, {
            "object_class": "bottle", "color": "blue", "camera_id": "cam_prot",
            "expected_zone": "desk", "monitoring_mode": "TRACK_ONLY",
            "missing_confirm_s": 1.0, "min_frames_confirm": 1,
        })
        i_obj = protection_service.upsert_physical_object(db, {
            "object_class": "book", "color": "tan", "camera_id": "cam_prot",
            "expected_zone": "desk", "monitoring_mode": "IGNORE",
            "missing_confirm_s": 1.0, "min_frames_confirm": 1,
        })

        # Observation with low-confidence laptop (0.30 < 0.65): treated as not confidently visible
        res1 = memory_service.ingest_observation(
            db, camera_id="cam_prot", ts=t0, zone_name="desk",
            objects=[{"object_id": p_obj["object_id"], "object_class": "laptop",
                      "color": "black", "confidence": 0.30, "bbox": [100, 100, 50, 40]}],
        )
        assert res1["protection"]["alerts"] == []

        # Visibility check: when camera is reconnecting, missing escalation is skipped
        from app.models import Observation
        obs_stub = db.get(Observation, res1["observation"]["observation_id"])
        vis_res = protection_service.evaluate_observation(
            db, obs_stub, [], camera_live_status="reconnecting")
        assert vis_res["skipped_reason"] == "camera_reconnecting"
        assert vis_res["alerts"] == []

        # Second absent observation after >=10s -> PROTECTED laptop triggers alert,
        # while TRACK_ONLY bottle and IGNORE book NEVER trigger protection alerts.
        res2 = memory_service.ingest_observation(
            db, camera_id="cam_prot", ts=t0 + 15.0, zone_name="desk", objects=[],
        )
        alerts = res2["protection"]["alerts"]
        assert len(alerts) == 1
        assert alerts[0]["object_id"] == p_obj["object_id"]

        all_alerts = protection_service.list_alerts(db, camera_id="cam_prot")
        assert all(a["object_id"] == p_obj["object_id"] for a in all_alerts)
        assert not any(a["object_id"] in (t_obj["object_id"], i_obj["object_id"]) for a in all_alerts)

        # Graph rebuild succeeds idempotently
        stats = graph_service.rebuild_graph(db)
        assert stats["nodes"] > 0 and stats["edges"] > 0
    finally:
        db.close()
