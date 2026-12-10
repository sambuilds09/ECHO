"""Query-parser gold cases (Phase 13.4, SS-2/4/6/7 style)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.query_parser import parse

CAMS = [{"camera_id": "cam_01", "name": "Auditorium Entrance"},
        {"camera_id": "cam_02", "name": "Seminar Hall"}]
NOW = time.time()


def test_locate_last_with_synonym():
    p = parse("Where was the projector last seen?", CAMS, NOW)
    assert p.intent == "locate_last"
    assert "tv" in p.mapped_classes
    assert "object_last_seen" in p.event_types


def test_bag_synonym_expansion():
    p = parse("where is my bag", CAMS, NOW)
    assert set(p.mapped_classes) >= {"backpack", "handbag", "suitcase"}


def test_crowd_intent_and_camera_match():
    p = parse("When did a crowd form near the auditorium?", CAMS, NOW)
    assert p.intent == "crowd_query"
    assert p.event_types == ["crowd_formed", "crowd_dispersed"]
    assert p.camera_ids == ["cam_01"]


def test_time_today_and_after():
    p = parse("what happened in the seminar hall today after 4 pm", CAMS, NOW)
    assert p.camera_ids == ["cam_02"]
    assert p.time_range is not None
    lo, hi = p.time_range
    # lo must be 16:00 IST today regardless of current time of day
    from datetime import datetime, timezone, timedelta
    IST = timezone(timedelta(hours=5, minutes=30))
    lo_dt = datetime.fromtimestamp(lo, IST)
    assert (lo_dt.hour, lo_dt.minute) == (16, 0)
    assert lo_dt.date() == datetime.fromtimestamp(NOW, IST).date()
    assert hi <= NOW + 120


def test_yesterday_range_is_full_day():
    p = parse("backpack yesterday", CAMS, NOW)
    lo, hi = p.time_range
    assert 86000 <= hi - lo <= 87000


def test_unknown_object_flagged():
    p = parse("where was the elephant last seen", CAMS, NOW)
    assert p.mapped_classes == []
    assert p.unknown_object == "elephant"


def test_gibberish_is_general_search():
    p = parse("asdf qwer zxcv", CAMS, NOW)
    assert p.intent == "general_search"
    assert p.event_types is None
    assert p.camera_ids is None


def test_all_coco_everyday_and_dynamic_known_classes():
    p1 = parse("where was my cup last seen?", CAMS, NOW)
    assert p1.mapped_classes == ["cup"]
    assert p1.unknown_object is None

    p2 = parse("when was the keyboard detected?", CAMS, NOW)
    assert "keyboard" in p2.mapped_classes
    assert p2.unknown_object is None

    # Dynamically observed DB class resolves even if not in static SYNONYMS
    p3 = parse("where was the elephant last seen", CAMS, NOW, known_classes=["elephant"])
    assert p3.mapped_classes == ["elephant"]
    assert p3.unknown_object is None


def test_disappearance_event_list():
    p = parse("Show all disappearance events from camera cam_02", CAMS, NOW)
    assert p.intent == "event_list"
    assert p.event_types == ["object_last_seen"]
    assert p.camera_ids == ["cam_02"]


def test_everything_that_disappeared():
    p = parse("Show me everything that disappeared from the Seminar Hall", CAMS, NOW)
    assert p.intent == "event_list"
    assert p.event_types == ["object_last_seen"]
    assert p.camera_ids == ["cam_02"]


def test_appearance_event_list():
    p = parse("List all appearance events from camera cam_01", CAMS, NOW)
    assert p.intent == "event_list"
    assert p.event_types == ["object_appeared"]
    assert p.camera_ids == ["cam_01"]


def test_relative_video_ranges():
    p = parse("find evidence between 4 and 10 seconds", CAMS, NOW)
    assert p.relative_time_range == (4.0, 10.0)
    assert p.relative_time_error is None

    p = parse("show detections before 8 seconds", CAMS, NOW)
    assert p.relative_time_range == (0.0, 8.0)

    p = parse("show detections after 12 seconds", CAMS, NOW)
    assert p.relative_time_range == (12.0, None)


def test_invalid_reversed_relative_video_ranges():
    p = parse("find evidence between 20 and 10 seconds", CAMS, NOW)
    assert p.relative_time_error is not None


def test_malformed_relative_video_range():
    p = parse("find evidence between four and ten seconds", CAMS, NOW)
    assert p.relative_time_error is not None
