"""Demo scenario: ~100 minutes of simulated campus activity on two cameras.

Timeline (sim minutes from start):
  cam_02 Seminar Hall
    00-04  person p1 walks in carrying a laptop, places it on the table, leaves
    00-96  tv ("projector" proxy) on the table the whole morning
    78-80  person p2 enters, picks up the LAPTOP, walks out  -> laptop last seen
    94-96  person p3 enters, carries the TV out the door     -> tv last seen
    82-end cell phone left on the table (still visible at end)
  cam_01 Auditorium Entrance
    05-...  backpack placed near the door; removed at min 70  -> backpack last seen
    35-50   five people gather (crowd forms ~min 37, disperses ~min 50)
"""
from detector import SimObject, SimulatedDetector

MIN = 60.0
DURATION = 100 * MIN


def seminar_hall():
    objs = [
        # p1 brings the laptop
        SimObject(1, "person", 0, 4 * MIN,
                  [(0, 560, 230), (1 * MIN, 240, 220), (3 * MIN, 240, 220), (4 * MIN, 580, 230)]),
        SimObject(2, "laptop", 1 * MIN, 78.6 * MIN,
                  [(1 * MIN, 210, 140), (78 * MIN, 210, 140), (78.6 * MIN, 520, 180)], conf=0.84),
        # the "projector" (tv proxy) sits on the table all morning
        SimObject(3, "tv", 0, 95.5 * MIN,
                  [(0, 120, 125), (94 * MIN, 120, 125), (95.5 * MIN, 560, 160)], conf=0.88),
        # p2 takes the laptop
        SimObject(4, "person", 77 * MIN, 79 * MIN,
                  [(77 * MIN, 580, 230), (77.8 * MIN, 240, 225), (79 * MIN, 590, 230)]),
        # p3 carries the tv out
        SimObject(5, "person", 93.5 * MIN, 96 * MIN,
                  [(93.5 * MIN, 580, 230), (94.2 * MIN, 150, 225), (96 * MIN, 600, 230)]),
        # phone forgotten on the table
        SimObject(6, "cell phone", 82 * MIN, DURATION,
                  [(82 * MIN, 250, 142)], conf=0.74),
    ]
    return SimulatedDetector("CAM 02 - SEMINAR HALL", (82, 96, 120), objs, DURATION)


def auditorium():
    crowd = []
    arrivals = [35, 35.6, 36.2, 36.8, 37.4]           # staggered arrivals (min)
    departures = [48.5, 49, 49.4, 49.8, 50.2]
    xs = [180, 250, 320, 390, 460]
    for i, (a, dpt, x) in enumerate(zip(arrivals, departures, xs)):
        crowd.append(SimObject(10 + i, "person", a * MIN, dpt * MIN,
                               [(a * MIN, 600, 235), ((a + 0.6) * MIN, x, 230),
                                ((dpt - 0.4) * MIN, x, 230), (dpt * MIN, 610, 235)]))
    objs = [
        SimObject(20, "backpack", 5 * MIN, 70.4 * MIN,
                  [(5 * MIN, 470, 250), (70 * MIN, 470, 250), (70.4 * MIN, 580, 240)], conf=0.8),
        SimObject(21, "person", 4.5 * MIN, 6 * MIN,
                  [(4.5 * MIN, 600, 235), (5 * MIN, 470, 225), (6 * MIN, 610, 235)]),
        SimObject(22, "person", 69.5 * MIN, 71 * MIN,
                  [(69.5 * MIN, 600, 235), (70 * MIN, 470, 225), (71 * MIN, 615, 235)]),
        *crowd,
    ]
    return SimulatedDetector("CAM 01 - AUDITORIUM ENTRANCE", (96, 88, 110), objs, DURATION)


CAMERAS = {
    "cam_01": {"name": "Auditorium Entrance", "factory": auditorium,
               "location_desc": "Ground floor, main auditorium doors"},
    "cam_02": {"name": "Seminar Hall", "factory": seminar_hall,
               "location_desc": "First floor, facing the stage table"},
}
