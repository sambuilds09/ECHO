"""Tests for Physical World Memory, Reality Replay, Evidence-Backed Search,
Intelligent Object Protection, Memory Graph, What-If Physical Intelligence,
credential protection, and the Final Acceptance Test scenario.
"""
import base64
import io
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_physmem_")
os.environ["ECHO_DATA_DIR"] = _tmp
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
KEY = {"X-Echo-Key": "dev-key"}
T0 = time.time() - 600.0


def _render_desk_b64(items: list[dict]) -> str:
    """Render a real JPEG image of the desk scene for stored snapshot evidence."""
    img = Image.new("RGB", (640, 360), (42, 46, 54))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 80, 600, 320], outline=(110, 90, 70), width=3)  # desk zone
    colors = {
        "red": (195, 45, 45),
        "blue": (45, 95, 200),
        "black": (25, 25, 30),
        "tan": (210, 195, 160),
    }
    for it in items:
        x, y, w, h = it["bbox"]
        c = colors.get(it.get("color"), (180, 180, 180))
        d.rectangle([x, y, x + w, y + h], fill=c, outline=(240, 240, 240), width=1)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


INITIAL_DESK = [
    {"object_class": "backpack", "color": "red", "label": "red backpack",
     "bbox": [80, 140, 44, 56], "confidence": 0.91},
    {"object_class": "bottle", "color": "blue", "label": "blue bottle",
     "bbox": [200, 150, 22, 48], "confidence": 0.88},
    {"object_class": "book", "color": "tan", "label": "notebook",
     "bbox": [300, 170, 46, 34], "confidence": 0.86},
    {"object_class": "laptop", "color": "black", "label": "black laptop",
     "bbox": [410, 150, 64, 40], "confidence": 0.94},
]


@pytest.fixture(scope="module")
def desk_setup():
    # Register camera with RTSP credentials — verify password is never exposed
    r = client.post("/api/cameras", json={
        "camera_id": "cam_desk",
        "name": "Desk Camera",
        "location_desc": "Study room desk",
        "stream_url": "rtsp://admin:SuperSecret99@192.168.1.50/stream1",
        "mode": "model",
    }, headers=KEY)
    assert r.status_code == 200

    # Define expected "desk" zone
    rz = client.post("/api/protection/zones", json={
        "camera_id": "cam_desk",
        "name": "desk",
        "bbox": [40, 80, 560, 240],
        "description": "Main work desk surface",
    })
    assert rz.status_code == 201

    # Learn initial desk setup
    r_bl = client.post("/api/memory/baselines/learn", json={
        "camera_id": "cam_desk",
        "name": "Initial Desk Setup",
        "zone_name": "desk",
        "ts": T0,
        "objects": INITIAL_DESK,
        "snapshot_b64": _render_desk_b64(INITIAL_DESK),
        "activate": True,
    })
    assert r_bl.status_code == 201, r_bl.text
    return r_bl.json()


def test_camera_credentials_never_exposed(desk_setup):
    cams = client.get("/api/cameras").json()
    raw = str(cams)
    assert "SuperSecret99" not in raw
    assert "admin:" not in raw
    cam = next(c for c in cams if c["camera_id"] == "cam_desk")
    assert "***:***@" in cam["configured_stream_url"]


def test_final_acceptance_scenario(desk_setup):
    bl_id = desk_setup["baseline_id"]
    assert len(desk_setup["objects"]) == 4
    assert desk_setup["snapshot_url"]
    assert client.get(desk_setup["snapshot_url"]).status_code == 200

    # 1. Move backpack (+70px), remove bottle, move laptop (+70px), keep notebook
    changed_objs = [
        {"object_class": "backpack", "color": "red", "label": "red backpack",
         "bbox": [150, 140, 44, 56], "confidence": 0.90},
        {"object_class": "book", "color": "tan", "label": "notebook",
         "bbox": [300, 170, 46, 34], "confidence": 0.87},
        {"object_class": "laptop", "color": "black", "label": "black laptop",
         "bbox": [480, 150, 64, 40], "confidence": 0.93},
    ]
    r_obs = client.post("/api/memory/observations/ingest", json={
        "camera_id": "cam_desk",
        "ts": T0 + 120.0,
        "zone_name": "desk",
        "objects": changed_objs,
        "snapshot_b64": _render_desk_b64(changed_objs),
    })
    assert r_obs.status_code == 201
    obs2 = r_obs.json()["observation"]
    assert client.get(obs2["snapshot_url"]).status_code == 200

    # 2. Ask what changed on the desk
    r_chg = client.post("/api/search", json={"query": "What changed on the desk?"})
    assert r_chg.status_code == 200
    chg = r_chg.json()
    assert chg["provenance"] == "OBSERVED"
    assert obs2["observation_id"] in chg["grounded_on"]
    assert bl_id in chg["grounded_on"]
    bdiff = chg["baseline_diff"]
    moved_labels = {m["label"] for m in bdiff["moved"]}
    disappeared_labels = {d["label"] for d in bdiff["disappeared"]}
    unchanged_labels = {u["label"] for u in bdiff["unchanged"]}
    assert {"red backpack", "black laptop"} <= moved_labels
    assert "blue bottle" in disappeared_labels
    assert "notebook" in unchanged_labels
    assert client.get(bdiff["before"]["snapshot_url"]).status_code == 200
    assert client.get(bdiff["after"]["snapshot_url"]).status_code == 200

    # 3. Search when the backpack was last seen / detected
    r_bp = client.post("/api/search", json={"query": "When was the backpack last detected?"})
    bp = r_bp.json()
    assert bp["provenance"] == "OBSERVED"
    assert bp["grounded_on"] == [obs2["observation_id"]]
    top_bp = bp["results"][0]
    assert top_bp["object_class"] == "backpack"
    assert top_bp["zone"] == "desk"
    assert top_bp["confidence"] == pytest.approx(0.90, abs=0.01)
    assert abs(top_bp["ts"] - (T0 + 120.0)) < 1.0
    assert len(top_bp["evidence"]) >= 1
    assert client.get(top_bp["evidence"][0]["url"]).status_code == 200

    # Also verify "Where was my laptop last seen?"
    r_lp = client.post("/api/search", json={"query": "Where was my laptop last seen?"})
    lp = r_lp.json()
    assert lp["provenance"] == "OBSERVED"
    assert lp["results"][0]["object_class"] == "laptop"
    assert lp["results"][0]["zone"] == "desk"

    # 4. Protect the laptop and remove it from its expected zone
    objs = client.get("/api/protection/objects", params={"camera_id": "cam_desk"}).json()["objects"]
    laptop_obj = next(o for o in objs if o["object_class"] == "laptop")
    backpack_obj = next(o for o in objs if o["object_class"] == "backpack")

    r_prot = client.patch(f"/api/protection/objects/{laptop_obj['object_id']}", json={
        "monitoring_mode": "PROTECTED",
        "expected_zone": "desk",
        "missing_confirm_s": 15.0,
        "min_frames_confirm": 3,
        "conf_threshold": 0.50,
        "cooldown_s": 60.0,
    })
    assert r_prot.status_code == 200
    assert r_prot.json()["monitoring_mode"] == "PROTECTED"

    # Frame 1 & 2 without laptop -> MISSING_PENDING (multi-frame confirmation prevents premature alert)
    no_laptop = [o for o in changed_objs if o["object_class"] != "laptop"]
    for dt in (130.0, 138.0):
        res = client.post("/api/memory/observations/ingest", json={
            "camera_id": "cam_desk",
            "ts": T0 + dt,
            "objects": no_laptop,
            "snapshot_b64": _render_desk_b64(no_laptop),
        }).json()
        assert res["protection"]["alerts"] == []

    # Frame 3 after confirmation window (>= 15s since T0+130) -> CONFIRMED alert
    res3 = client.post("/api/memory/observations/ingest", json={
        "camera_id": "cam_desk",
        "ts": T0 + 150.0,
        "objects": no_laptop,
        "snapshot_b64": _render_desk_b64(no_laptop),
    }).json()
    alerts = res3["protection"]["alerts"]
    assert len(alerts) == 1
    al = alerts[0]
    assert al["alert_type"] == "OBJECT_MISSING"
    assert al["status"] == "CONFIRMED"
    assert "theft" not in al["message"].lower()
    assert "stolen" not in al["message"].lower()
    assert client.get(al["evidence_snapshot_url"]).status_code == 200

    # Cooldown check: another missing frame within 60s must NOT emit duplicate alert
    res4 = client.post("/api/memory/observations/ingest", json={
        "camera_id": "cam_desk",
        "ts": T0 + 165.0,
        "objects": no_laptop,
    }).json()
    assert res4["protection"]["alerts"] == []

    # Verify alert is persisted
    all_alerts = client.get("/api/protection/alerts", params={"camera_id": "cam_desk"}).json()["alerts"]
    assert any(a["alert_id"] == al["alert_id"] for a in all_alerts)

    # 5. Zone exit check after cooldown expires: laptop reappears outside desk bbox -> 3 frames -> ZONE_EXIT
    outside_laptop = no_laptop + [
        {"object_class": "laptop", "color": "black", "label": "black laptop",
         "bbox": [5, 5, 64, 40], "confidence": 0.92},
    ]
    exit_alerts = []
    for dt in (225.0, 230.0, 235.0):
        r_ex = client.post("/api/memory/observations/ingest", json={
            "camera_id": "cam_desk",
            "ts": T0 + dt,
            "objects": outside_laptop,
            "snapshot_b64": _render_desk_b64(outside_laptop),
        }).json()
        exit_alerts.extend(r_ex["protection"]["alerts"])
    assert len(exit_alerts) == 1
    assert exit_alerts[0]["alert_type"] == "ZONE_EXIT"

    # 6. Simulate another hypothetical removal using What-If mode
    alerts_before_sim = len(client.get("/api/protection/alerts").json()["alerts"])
    r_sim = client.post("/api/whatif/simulate", json={
        "action": "remove",
        "object_id": laptop_obj["object_id"],
        "camera_id": "cam_desk",
    })
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["provenance"] == "SIMULATED"
    assert sim["is_simulation"] is True
    assert "SIMULATION" in sim["answer"]
    assert sim["potential_alerts"][0]["would_trigger"] is True

    # Also test NL What-If via /api/search for removing the red backpack
    r_nl_sim = client.post("/api/search", json={
        "query": "What if I remove the red backpack from the desk?",
    })
    nl_sim = r_nl_sim.json()
    assert nl_sim["provenance"] == "SIMULATED"
    assert nl_sim["grounded_on"] == []
    assert "SIMULATION" in nl_sim["answer"]
    assert backpack_obj["monitoring_mode"] == "TRACK_ONLY"

    # Ensure simulation never creates real alerts
    alerts_after_sim = len(client.get("/api/protection/alerts").json()["alerts"])
    assert alerts_after_sim == alerts_before_sim


def test_editable_and_repeatable_baselines(desk_setup):
    bl_id = desk_setup["baseline_id"]
    # Edit baseline metadata
    upd = client.patch(f"/api/memory/baselines/{bl_id}", json={
        "name": "Morning Desk Baseline",
        "notes": "Updated note",
    }).json()
    assert upd["name"] == "Morning Desk Baseline"

    # Add an extra expected item, edit it, then remove it
    added = client.post(f"/api/memory/baselines/{bl_id}/objects", json={
        "object_class": "cell phone",
        "color": "black",
        "label": "work phone",
        "expected_zone": "desk",
        "bbox": [520, 200, 18, 32],
    }).json()
    phone_row = next(o for o in added["objects"] if o["label"] == "work phone")

    edited = client.patch(
        f"/api/memory/baselines/{bl_id}/objects/{phone_row['id']}",
        json={"label": "personal phone"},
    ).json()
    assert any(o["label"] == "personal phone" for o in edited["objects"])

    removed = client.delete(
        f"/api/memory/baselines/{bl_id}/objects/{phone_row['id']}",
    ).json()
    assert not any(o["id"] == phone_row["id"] for o in removed["objects"])

    # Create a second repeatable baseline and verify active flag switches cleanly
    bl2 = client.post("/api/memory/baselines/learn", json={
        "camera_id": "cam_desk",
        "name": "Afternoon Desk Setup",
        "zone_name": "desk",
        "ts": T0 + 300.0,
        "objects": INITIAL_DESK,
        "activate": True,
    }).json()
    assert bl2["is_active"] is True
    bl1_now = client.get(f"/api/memory/baselines/{bl_id}").json()
    assert bl1_now["is_active"] is False

    # Re-activate initial baseline
    client.patch(f"/api/memory/baselines/{bl_id}", json={"is_active": True})
    assert client.get(f"/api/memory/baselines/{bl_id}").json()["is_active"] is True


def test_reality_replay_and_memory_graph(desk_setup):
    obs_list = client.get("/api/memory/observations", params={"camera_id": "cam_desk"}).json()["observations"]
    assert len(obs_list) >= 2
    earliest = obs_list[-1]
    latest = obs_list[0]

    rdiff = client.post("/api/replay/diff", json={
        "camera_id": "cam_desk",
        "obs_a_id": earliest["observation_id"],
        "obs_b_id": latest["observation_id"],
    }).json()
    assert rdiff["sufficient_evidence"] is True
    assert rdiff["provenance"] == "OBSERVED"
    assert len(rdiff["timeline"]) >= 2
    ts_list = [item["ts"] for item in rdiff["timeline"]]
    assert ts_list == sorted(ts_list)

    # Insufficient evidence check for camera with no observations
    empty_diff = client.post("/api/replay/diff", json={"camera_id": "cam_nonexistent"}).json()
    assert empty_diff["sufficient_evidence"] is False

    # Memory graph nodes, relations, and persistent identity check
    g = client.get("/api/graph", params={"camera_id": "cam_desk"}).json()
    rels = {e["relation"] for e in g["edges"]}
    assert {"OBSERVED_IN", "ASSOCIATED_WITH", "MOVED_TO", "BEFORE", "AFTER"} <= rels
    ntypes = {n["node_type"] for n in g["nodes"]}
    assert {"OBJECT", "CAMERA", "ZONE", "OBSERVATION", "BASELINE", "EVENT"} <= ntypes

    # Verify persistent object count has only 1 black laptop (not duplicated across observations)
    objs = client.get("/api/protection/objects", params={"camera_id": "cam_desk"}).json()["objects"]
    laptops = [o for o in objs if o["object_class"] == "laptop"]
    assert len(laptops) == 1

    # Object-specific subgraph endpoint
    og = client.get(f"/api/graph/object/{laptops[0]['object_id']}").json()
    assert og["object"]["object_id"] == laptops[0]["object_id"]
    assert len(og["chronological_edges"]) >= 1


def test_insufficient_evidence_search_never_fabricates():
    r = client.post("/api/search", json={"query": "Where was my umbrella last seen?"})
    body = r.json()
    assert body["grounded_on"] == []
    assert "no memory" in body["answer"].lower() or "no matching" in body["answer"].lower()


def test_ack_and_resolve_alert(desk_setup):
    alerts = client.get("/api/protection/alerts", params={"camera_id": "cam_desk"}).json()["alerts"]
    assert len(alerts) >= 1
    aid = alerts[0]["alert_id"]
    ack = client.post(f"/api/protection/alerts/{aid}/ack", json={"status": "ACKNOWLEDGED"}).json()
    assert ack["status"] == "ACKNOWLEDGED"
    res = client.post(f"/api/protection/alerts/{aid}/ack", json={"status": "RESOLVED"}).json()
    assert res["status"] == "RESOLVED"
