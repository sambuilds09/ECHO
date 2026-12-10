"""SQLAlchemy ORM models — mirrors the Phase 6 DDL and Physical World Memory extensions.
Works on SQLite and Postgres."""
from sqlalchemy import (Column, String, Text, Boolean, Integer, Float, JSON,
                        DateTime, ForeignKey, Index, UniqueConstraint, func)
from sqlalchemy.orm import relationship

from .db import Base


class Camera(Base):
    __tablename__ = "cameras"
    camera_id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    location_desc = Column(Text)
    stream_url = Column(Text)
    mode = Column(String, nullable=False, default="demo")  # demo | model
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Track(Base):
    __tablename__ = "tracks"
    track_uid = Column(String, primary_key=True)
    camera_id = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    object_class = Column(String, nullable=False)
    attributes = Column(JSON, default=dict)
    first_seen = Column(Float, nullable=False)   # unix seconds
    last_seen = Column(Float, nullable=False)
    best_conf = Column(Float, nullable=False)
    hit_count = Column(Integer, nullable=False, default=0)
    status = Column(String, nullable=False, default="active")

    __table_args__ = (Index("idx_tracks_class_lastseen", "object_class", "last_seen"),)


class Event(Base):
    __tablename__ = "events"
    event_id = Column(String, primary_key=True)
    event_type = Column(String, nullable=False)
    object_class = Column(String)
    attributes = Column(JSON, default=dict)
    track_uid = Column(String, ForeignKey("tracks.track_uid"))
    camera_id = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    zone = Column(String)
    ts = Column(Float, nullable=False)           # unix seconds (canonical)
    ts_start = Column(Float)
    ts_end = Column(Float)
    confidence = Column(Float)
    bbox = Column(JSON)
    position_hint = Column(String)
    description = Column(Text, nullable=False)
    meta = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    evidence = relationship("Evidence", back_populates="event", cascade="all, delete-orphan")
    camera = relationship("Camera")

    __table_args__ = (
        Index("idx_events_ts", "ts"),
        Index("idx_events_type_class", "event_type", "object_class", "ts"),
        Index("idx_events_camera_ts", "camera_id", "ts"),
    )


class Evidence(Base):
    __tablename__ = "evidence"
    evidence_id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String, ForeignKey("events.event_id"), nullable=False)
    kind = Column(String, nullable=False)        # frame | frame_last | clip
    file_path = Column(Text, nullable=False)     # relative to EVIDENCE_DIR
    mime_type = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    event = relationship("Event", back_populates="evidence")


class QueryLog(Base):
    __tablename__ = "queries_log"
    id = Column(Integer, primary_key=True, autoincrement=True)
    query_text = Column(Text)
    parsed = Column(JSON)
    top_event_id = Column(String)
    latency_ms = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ---------------------------------------------------------------------------
# Physical World Memory & Intelligence Engine tables
# ---------------------------------------------------------------------------
class Zone(Base):
    __tablename__ = "zones"
    zone_id = Column(String, primary_key=True)
    camera_id = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    name = Column(String, nullable=False)
    bbox = Column(JSON, nullable=True)           # [x, y, w, h] in frame coords
    description = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (Index("idx_zones_camera", "camera_id"),)


class Observation(Base):
    __tablename__ = "observations"
    observation_id = Column(String, primary_key=True)
    camera_id = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    zone_id = Column(String, nullable=True)
    zone_name = Column(String, nullable=True)
    recording_id = Column(String, nullable=True)
    session_id = Column(String, nullable=True)
    video_offset_s = Column(Float, nullable=True)
    ts = Column(Float, nullable=False)
    source = Column(String, nullable=False, default="camera_snapshot")
    snapshot_path = Column(Text, nullable=True)  # relative to SNAPSHOT_DIR
    frame_w = Column(Integer, nullable=False, default=640)
    frame_h = Column(Integer, nullable=False, default=360)
    objects_json = Column(JSON, default=list)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index("idx_obs_camera_ts", "camera_id", "ts"),
        Index("idx_obs_recording_ts", "recording_id", "ts"),
    )


class Baseline(Base):
    __tablename__ = "baselines"
    baseline_id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    camera_id = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    zone_id = Column(String, nullable=True)
    zone_name = Column(String, nullable=True)
    observation_id = Column(String, ForeignKey("observations.observation_id"), nullable=True)
    snapshot_path = Column(Text, nullable=True)  # relative to SNAPSHOT_DIR
    notes = Column(Text, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at_ts = Column(Float, nullable=False)
    updated_at_ts = Column(Float, nullable=False)

    objects = relationship("BaselineObject", back_populates="baseline",
                           cascade="all, delete-orphan")

    __table_args__ = (Index("idx_baselines_cam_active", "camera_id", "is_active"),)


class BaselineObject(Base):
    __tablename__ = "baseline_objects"
    id = Column(Integer, primary_key=True, autoincrement=True)
    baseline_id = Column(String, ForeignKey("baselines.baseline_id"), nullable=False)
    object_id = Column(String, nullable=True)    # persistent PhysicalObject.object_id
    object_key = Column(String, nullable=False)
    object_class = Column(String, nullable=False)
    color = Column(String, nullable=True)
    label = Column(String, nullable=False)
    expected_zone = Column(String, nullable=True)
    bbox = Column(JSON, nullable=True)
    centroid = Column(JSON, nullable=True)
    confidence = Column(Float, nullable=False, default=0.8)
    snapshot_path = Column(Text, nullable=True)
    attributes = Column(JSON, default=dict)

    baseline = relationship("Baseline", back_populates="objects")


class PhysicalObject(Base):
    """Persistent logical object identity decoupled from transient tracker IDs."""
    __tablename__ = "physical_objects"
    object_id = Column(String, primary_key=True)
    canonical_name = Column(String, nullable=False)
    object_class = Column(String, nullable=False)
    color = Column(String, nullable=True)
    camera_id = Column(String, nullable=True)
    recording_id = Column(String, nullable=True)
    expected_zone = Column(String, nullable=True)
    monitoring_mode = Column(String, nullable=False, default="TRACK_ONLY")  # PROTECTED | TRACK_ONLY | IGNORE
    missing_confirm_s = Column(Float, nullable=False, default=15.0)
    min_frames_confirm = Column(Integer, nullable=False, default=3)
    conf_threshold = Column(Float, nullable=False, default=0.50)
    cooldown_s = Column(Float, nullable=False, default=60.0)
    last_seen_ts = Column(Float, nullable=True)
    last_camera_id = Column(String, nullable=True)
    last_zone = Column(String, nullable=True)
    last_bbox = Column(JSON, nullable=True)
    last_centroid = Column(JSON, nullable=True)
    last_confidence = Column(Float, nullable=True)
    last_snapshot_path = Column(Text, nullable=True)
    status = Column(String, nullable=False, default="PRESENT")
    missing_since_ts = Column(Float, nullable=True)
    missing_frames = Column(Integer, nullable=False, default=0)
    zone_exit_frames = Column(Integer, nullable=False, default=0)
    last_alert_ts = Column(Float, nullable=True)
    attributes = Column(JSON, default=dict)
    created_at_ts = Column(Float, nullable=False)
    updated_at_ts = Column(Float, nullable=False)

    __table_args__ = (
        Index("idx_physobj_class_color", "object_class", "color"),
        Index("idx_physobj_mode", "monitoring_mode"),
    )


class ProtectionAlert(Base):
    __tablename__ = "protection_alerts"
    alert_id = Column(String, primary_key=True)
    object_id = Column(String, ForeignKey("physical_objects.object_id"), nullable=False)
    camera_id = Column(String, nullable=False)
    zone = Column(String, nullable=True)
    alert_type = Column(String, nullable=False)  # OBJECT_MISSING | ZONE_EXIT | BASELINE_DRIFT
    status = Column(String, nullable=False, default="CONFIRMED")  # CONFIRMED | ACKNOWLEDGED | RESOLVED
    severity = Column(String, nullable=False, default="ATTENTION")
    message = Column(Text, nullable=False)
    evidence_snapshot = Column(Text, nullable=True)
    confidence = Column(Float, nullable=True)
    frames_confirmed = Column(Integer, nullable=False, default=1)
    ts = Column(Float, nullable=False)
    meta = Column(JSON, default=dict)

    __table_args__ = (Index("idx_alerts_ts_status", "ts", "status"),)


class GraphNode(Base):
    __tablename__ = "graph_nodes"
    node_id = Column(String, primary_key=True)
    node_type = Column(String, nullable=False)  # OBJECT | CAMERA | ZONE | OBSERVATION | EVENT | BASELINE
    label = Column(String, nullable=False)
    ref_id = Column(String, nullable=False)
    ts = Column(Float, nullable=True)
    props = Column(JSON, default=dict)

    __table_args__ = (Index("idx_graph_nodes_type", "node_type"),)


class GraphEdge(Base):
    __tablename__ = "graph_edges"
    edge_id = Column(Integer, primary_key=True, autoincrement=True)
    src_node_id = Column(String, ForeignKey("graph_nodes.node_id"), nullable=False)
    dst_node_id = Column(String, ForeignKey("graph_nodes.node_id"), nullable=False)
    relation = Column(String, nullable=False)  # OBSERVED_IN | ASSOCIATED_WITH | MOVED_TO | BEFORE | AFTER | BASELINE_OF
    weight = Column(Float, nullable=False, default=1.0)
    ts = Column(Float, nullable=True)
    props = Column(JSON, default=dict)

    __table_args__ = (
        Index("idx_graph_edges_src", "src_node_id", "relation"),
        Index("idx_graph_edges_dst", "dst_node_id", "relation"),
        UniqueConstraint("src_node_id", "dst_node_id", "relation", "ts", name="uq_graph_edge"),
    )


# ---------------------------------------------------------------------------
# Person Tracking + Synchronized Video Memory tables (privacy-preserving)
# ---------------------------------------------------------------------------
class VideoRecording(Base):
    __tablename__ = "video_recordings"
    recording_id = Column(String, primary_key=True)
    camera_id = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    camera_name = Column(String, nullable=True)
    zone_name = Column(String, nullable=True)
    session_id = Column(String, nullable=True)
    source_type = Column(String, nullable=False, default="live")       # live | imported
    status = Column(String, nullable=False, default="recording")       # recording | stopped | imported
    original_filename = Column(String, nullable=True)
    file_path = Column(Text, nullable=True)       # relative to RECORDINGS_DIR
    file_size_bytes = Column(Integer, nullable=True)
    mime_type = Column(String, nullable=False, default="video/mp4")
    start_ts = Column(Float, nullable=False)      # footage timeline start (capture_ts if known, else 0-relative synthetic or import baseline clearly marked)
    end_ts = Column(Float, nullable=True)
    capture_ts = Column(Float, nullable=True)     # explicit original recording start unix ts if provided
    capture_ts_source = Column(String, nullable=True)  # user_provided | unverified_relative
    import_ts = Column(Float, nullable=True)
    duration_s = Column(Float, nullable=False, default=0.0)
    fps = Column(Float, nullable=False, default=4.0)
    frame_count = Column(Integer, nullable=False, default=0)
    width = Column(Integer, nullable=False, default=640)
    height = Column(Integer, nullable=False, default=360)
    frame_timestamps_json = Column(JSON, default=list)  # unix ts aligned 1:1 with frame indices
    processing_status = Column(String, nullable=False, default="ready")  # ready | queued | processing | completed | failed | cancelled | interrupted
    processing_progress = Column(Float, nullable=False, default=0.0)
    processing_fps = Column(Float, nullable=True)
    processed_frames = Column(Integer, nullable=False, default=0)
    total_frames = Column(Integer, nullable=False, default=0)
    processing_error = Column(Text, nullable=True)
    analysis_summary = Column(JSON, default=dict)
    source = Column(String, nullable=False, default="camera_recording")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index("idx_rec_cam_start", "camera_id", "start_ts"),
        Index("idx_rec_source_type", "source_type"),
    )


class PersonSessionTrack(Base):
    """Session-scoped person trajectory record (Person #1, Person #2).
    Never a real-world identity or cross-camera identity."""
    __tablename__ = "person_session_tracks"
    person_uid = Column(String, primary_key=True)
    camera_id = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    session_id = Column(String, nullable=False)
    recording_id = Column(String, nullable=True)
    person_label = Column(String, nullable=False)   # e.g. "Person #1"
    person_num = Column(Integer, nullable=False)
    raw_track_id = Column(Integer, nullable=True)
    status = Column(String, nullable=False, default="ACTIVE")  # ACTIVE | OCCLUDED | LEFT
    first_seen_ts = Column(Float, nullable=False)
    last_seen_ts = Column(Float, nullable=False)
    visible_duration_s = Column(Float, nullable=False, default=0.0)
    entry_ts = Column(Float, nullable=True)
    exit_ts = Column(Float, nullable=True)
    avg_confidence = Column(Float, nullable=False, default=0.0)
    best_confidence = Column(Float, nullable=False, default=0.0)
    point_count = Column(Integer, nullable=False, default=0)
    distance_px = Column(Float, nullable=False, default=0.0)
    trajectory_summary_json = Column(JSON, default=list)
    zones_visited_json = Column(JSON, default=list)
    reassociation_count = Column(Integer, nullable=False, default=0)

    points = relationship("PersonTrackPoint", back_populates="person_track",
                          cascade="all, delete-orphan")
    interactions = relationship("PersonObjectInteraction", back_populates="person_track",
                                cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_person_cam_ts", "camera_id", "first_seen_ts"),
        Index("idx_person_rec", "recording_id"),
    )


class PersonTrackPoint(Base):
    __tablename__ = "person_track_points"
    id = Column(Integer, primary_key=True, autoincrement=True)
    person_uid = Column(String, ForeignKey("person_session_tracks.person_uid"), nullable=False)
    camera_id = Column(String, nullable=False)
    recording_id = Column(String, nullable=True)
    ts = Column(Float, nullable=False)
    video_offset_s = Column(Float, nullable=True)
    bbox = Column(JSON, nullable=False)
    centroid = Column(JSON, nullable=False)
    confidence = Column(Float, nullable=False)
    zone = Column(String, nullable=True)
    reassociated = Column(Boolean, nullable=False, default=False)

    person_track = relationship("PersonSessionTrack", back_populates="points")

    __table_args__ = (Index("idx_ptp_person_ts", "person_uid", "ts"),)


class ActivityEvent(Base):
    """Persisted conservative human-activity state for an existing anonymous track."""
    __tablename__ = "activity_events"
    activity_event_id = Column(String, primary_key=True)
    person_uid = Column(String, ForeignKey("person_session_tracks.person_uid"), nullable=False)
    person_label = Column(String, nullable=False)
    camera_id = Column(String, nullable=False)
    session_id = Column(String, nullable=False)
    recording_id = Column(String, nullable=True)
    activity = Column(String, nullable=False)
    status = Column(String, nullable=False, default="ACTIVE")  # ACTIVE | ENDED
    ts_start = Column(Float, nullable=False)
    ts_end = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False, default=0.0)
    model_version = Column(String, nullable=False)
    bbox = Column(JSON)
    video_offset_s = Column(Float, nullable=True)
    evidence_frame_url = Column(Text, nullable=True)
    evidence_frame_path = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    person_track = relationship("PersonSessionTrack")

    __table_args__ = (
        Index("idx_activity_person_ts", "person_uid", "ts_start"),
        Index("idx_activity_recording_ts", "recording_id", "ts_start"),
        Index("idx_activity_camera_activity", "camera_id", "activity"),
    )


class PersonObjectInteraction(Base):
    """Conservative visual+temporal person-object association.
    Never claims carrying/picking-up from proximity alone; uncertain cases
    stay explicitly marked UNVERIFIED."""
    __tablename__ = "person_object_interactions"
    interaction_id = Column(String, primary_key=True)
    person_uid = Column(String, ForeignKey("person_session_tracks.person_uid"), nullable=False)
    person_label = Column(String, nullable=False)
    camera_id = Column(String, nullable=False)
    recording_id = Column(String, nullable=True)
    object_class = Column(String, nullable=False)
    object_id = Column(String, nullable=True)
    relation_label = Column(String, nullable=False, default="NEAR_PERSON")
    verification_status = Column(String, nullable=False, default="UNVERIFIED")
    verified = Column(Boolean, nullable=False, default=False)
    evidence_note = Column(Text, nullable=False)
    first_ts = Column(Float, nullable=False)
    last_ts = Column(Float, nullable=False)
    duration_s = Column(Float, nullable=False, default=0.0)
    frame_count = Column(Integer, nullable=False, default=1)
    min_distance_px = Column(Float, nullable=False, default=0.0)
    max_iou = Column(Float, nullable=False, default=0.0)
    confidence = Column(Float, nullable=False, default=0.0)
    video_offset_s = Column(Float, nullable=True)

    person_track = relationship("PersonSessionTrack", back_populates="interactions")

    __table_args__ = (Index("idx_poi_person", "person_uid"),)
