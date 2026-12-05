"""Reproducible evaluation demo for the trained ECHO Event Model.

Storyline (SYNTHETIC scripted scenario, clearly labelled DEMO in the UI):
    1. person enters carrying a backpack        (t~5-13s)
    2. they stop; backpack becomes stationary   (t~13-17s)
    3. person walks away and exits              (t~17-25s)   -> model: OBJECT_LEFT_BEHIND
    4. five people arrive                       (t~70-80s)   -> rule : crowd_formed
    5. they stay, then leave                    (t~110-135s) -> rule : crowd_dispersed
    backpack remains in view until the end      (t=160s)

Run (backend must be up):
    cd edge && python3 run_model_demo.py

Everything flows through the EXISTING pipeline: SimulatedDetector ->
TrackManager -> EventEngine (deterministic rules + ModelEventRule) ->
uplink -> /api/ingest/event -> search.
"""
from detector import SimObject, SimulatedDetector


def demo_lab() -> SimulatedDetector:
    person1 = SimObject(1, "person", 5, 25,
                        [(5, 8, 220), (13, 300, 210), (17, 300, 210), (25, 630, 215)])
    backpack = SimObject(2, "backpack", 5, 160,
                         [(5, 22, 250), (13, 316, 242), (160, 316, 242)], conf=0.82)
    crowd = []
    for i in range(5):
        t_in = 70 + i * 2.2
        t_out = 110 + i * 4.5
        x = 150 + i * 75
        crowd.append(SimObject(10 + i, "person", t_in, t_out + 8,
                               [(t_in, 630, 230), (t_in + 6, x, 225),
                                (t_out, x, 225), (t_out + 8, 635, 232)]))
    return SimulatedDetector("CAM 05 - DEMO LAB", (104, 92, 86),
                             [person1, backpack, *crowd], duration=160, step=1.0)
