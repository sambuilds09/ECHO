"""Run the ECHO Event Model evaluation demo (see scenario_model_demo.py).

    cd edge && python3 run_model_demo.py [--backend http://127.0.0.1:8000]

Replays the scripted left-behind + crowd storyline through the FULL existing
pipeline with the trained model active, then the events are searchable, e.g.:
    "Where was the backpack left?"
"""
import argparse
import os
import time

from edge_agent import run_camera, _register
from scenario_model_demo import demo_lab
from uplink import Uplink

CAMERA_ID = "cam_05"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=os.getenv("BACKEND_URL", "http://127.0.0.1:8000"))
    args = ap.parse_args()
    key = os.getenv("ECHO_API_KEY", "dev-key")

    cfg = {"min_hits": 5, "conf_event": 0.55, "lost_timeout": 30.0,
           "crowd_n": 4, "crowd_sustain_s": 10.0}

    _register(args.backend, key, CAMERA_ID, "Demo Lab",
              "Model-demo room (scripted scenario)", "demo")
    det = demo_lab()
    offset = time.time() - det.duration          # scenario ends "now"
    uplink = Uplink(args.backend, api_key=key,
                    outbox_path=f"outbox_{CAMERA_ID}.db", sim_time_offset=offset)
    print(f"[{CAMERA_ID}] replaying EVENT-MODEL demo scenario ...")
    run_camera(CAMERA_ID, det, uplink, cfg, mode="DEMO", snapshot_every=0.5)


if __name__ == "__main__":
    main()
