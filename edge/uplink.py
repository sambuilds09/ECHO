"""Uplink: edge -> backend over HTTP multipart, with a SQLite outbox so
no event is lost while the backend/network is down (Phase 9.3)."""
from __future__ import annotations

import json
import sqlite3
import time

import requests


class Uplink:
    def __init__(self, backend_url: str, api_key: str = "dev-key",
                 outbox_path: str = "outbox.db", sim_time_offset: float = 0.0):
        self.base = backend_url.rstrip("/")
        self.key = api_key
        self.offset = sim_time_offset  # maps sim clock -> wall clock for demo data
        self.db = sqlite3.connect(outbox_path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS outbox(
            id INTEGER PRIMARY KEY, event_json TEXT, evidence BLOB, tries INT DEFAULT 0)""")
        self.sent = 0

    # -- public ---------------------------------------------------------
    def send(self, event: dict, evidence: list[tuple[str, bytes]]):
        event = self._shift_times(event)
        if not self._post(event, evidence):
            self._enqueue(event, evidence)
        else:
            self.flush()  # opportunistically drain backlog

    def send_snapshot(self, camera_id: str, jpeg: bytes, ts: float,
                      meta: dict | None = None, raw_jpeg: bytes | None = None) -> dict:
        files = {"file": ("snap.jpg", jpeg, "image/jpeg")}
        if raw_jpeg is not None:
            files["raw_file"] = ("raw.jpg", raw_jpeg, "image/jpeg")
        try:
            r = requests.post(f"{self.base}/api/ingest/snapshot",
                              data={"camera_id": camera_id, "ts": ts + self.offset,
                                    "meta": json.dumps(meta or {})},
                              files=files,
                              headers={"X-Echo-Key": self.key}, timeout=10)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass  # snapshots are best-effort
        return {}

    def send_person_frame(self, payload: dict) -> dict:
        try:
            shifted = dict(payload)
            shifted["ts"] = float(payload["ts"]) + self.offset
            for ev in shifted.get("events") or []:
                ev["ts"] = float(ev["ts"]) + self.offset
                if ev.get("first_seen_ts") is not None:
                    ev["first_seen_ts"] = float(ev["first_seen_ts"]) + self.offset
                if ev.get("last_seen_ts") is not None:
                    ev["last_seen_ts"] = float(ev["last_seen_ts"]) + self.offset
            r = requests.post(f"{self.base}/api/person-tracking/ingest",
                              json=shifted,
                              headers={"X-Echo-Key": self.key}, timeout=5)
            if r.status_code in (200, 201):
                return r.json()
        except requests.RequestException:
            pass
        return {}

    def start_recording(self, camera_id: str, fps: float = 4.0) -> str | None:
        try:
            r = requests.post(f"{self.base}/api/recordings/start",
                              json={"camera_id": camera_id, "fps": fps},
                              headers={"X-Echo-Key": self.key}, timeout=10)
            if r.status_code in (200, 201):
                return r.json().get("recording_id")
        except requests.RequestException:
            pass
        return None

    def stop_recording(self, camera_id: str, recording_id: str | None = None) -> dict:
        try:
            r = requests.post(f"{self.base}/api/recordings/stop",
                              json={"camera_id": camera_id, "recording_id": recording_id},
                              headers={"X-Echo-Key": self.key}, timeout=10)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        return {}

    def send_heartbeat(self, camera_id: str, meta: dict):
        try:
            requests.post(f"{self.base}/api/ingest/heartbeat",
                          data={"camera_id": camera_id, "meta": json.dumps(meta)},
                          headers={"X-Echo-Key": self.key}, timeout=5)
        except requests.RequestException:
            pass  # telemetry is best-effort

    def flush(self):
        rows = self.db.execute("SELECT id, event_json, evidence FROM outbox ORDER BY id").fetchall()
        for rid, ejson, eblob in rows:
            ev = json.loads(ejson)
            evidence = self._unpack(eblob)
            if self._post(ev, evidence):
                self.db.execute("DELETE FROM outbox WHERE id=?", (rid,))
                self.db.commit()
            else:
                break

    # -- internals ------------------------------------------------------
    def _shift_times(self, event: dict) -> dict:
        ev = json.loads(json.dumps(event))
        ev["timestamp"] += self.offset
        tr = ev.get("time_range")
        if tr:
            tr["start"] += self.offset
            tr["end"] += self.offset
        return ev

    EXT = {"image/jpeg": "jpg", "image/gif": "gif", "video/mp4": "mp4"}

    def _post(self, event: dict, evidence) -> bool:
        files = [("evidence", (f"{kind}.{self.EXT.get(mime, 'bin')}", data, mime))
                 for kind, data, mime in evidence]
        try:
            r = requests.post(f"{self.base}/api/ingest/event",
                              data={"event": json.dumps(event)}, files=files or None,
                              headers={"X-Echo-Key": self.key}, timeout=15)
            if r.status_code in (200, 201):
                self.sent += 1
                return True
            return False
        except requests.RequestException:
            return False

    def _enqueue(self, event, evidence):
        blob = json.dumps([[k, d.hex(), m] for k, d, m in evidence])
        self.db.execute("INSERT INTO outbox(event_json, evidence) VALUES(?,?)",
                        (json.dumps(event), blob))
        self.db.commit()

    @staticmethod
    def _unpack(blob) -> list[tuple[str, bytes, str]]:
        return [(k, bytes.fromhex(h), m) for k, h, m in json.loads(blob)]
