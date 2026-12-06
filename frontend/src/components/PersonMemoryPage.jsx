import { useEffect, useMemo, useRef, useState } from 'react'
import { api, fmtTime, getEchoKey, setEchoKey } from '../api'

const IMPORT_SEARCH_EXAMPLES = [
  'What objects appeared in this video?',
  'How many people were visible?',
  'When did Person #1 enter the camera view?',
  'Where was the backpack last observed?',
  'Show the movement timeline.',
  'Find the last observation of a bottle.',
  'Show the relevant video frame.',
]

const fmtCaptureTime = (ts, rec) => {
  if (ts == null) return '—'
  if (rec?.source_type === 'imported' && ts < 86_400_000) {
    return `+${Number(ts).toFixed(1)}s`
  }
  return fmtTime(ts)
}

export default function PersonMemoryPage({ onDataChanged }) {
  const [cams, setCams] = useState([])
  const [camFilter, setCamFilter] = useState('')
  const [liveRecordings, setLiveRecordings] = useState([])
  const [importedVideos, setImportedVideos] = useState([])
  const [selectedRec, setSelectedRec] = useState(null)
  const [people, setPeople] = useState([])
  const [selectedPersonUid, setSelectedPersonUid] = useState(null)
  const [timeline, setTimeline] = useState(null)
  const [interactions, setInteractions] = useState([])

  // Playback
  const [playOffset, setPlayOffset] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [showOverlay, setShowOverlay] = useState(true)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState(null)
  const [echoKey, setKeyState] = useState(getEchoKey())
  const timerRef = useRef(null)

  // Historical Video Upload state
  const [uploadFile, setUploadFile] = useState(null)
  const [impCamName, setImpCamName] = useState('')
  const [impZoneName, setImpZoneName] = useState('')
  const [impCaptureDt, setImpCaptureDt] = useState('')
  const [impProcessFps, setImpProcessFps] = useState('2.0')
  const [uploading, setUploading] = useState(false)
  const [uploadPct, setUploadPct] = useState(0)

  // Scoped video search state
  const [videoQuery, setVideoQuery] = useState('')
  const [videoSearchRes, setVideoSearchRes] = useState(null)
  const [videoSearchBusy, setVideoSearchBusy] = useState(false)

  const selectedIdRef = useRef(null)
  selectedIdRef.current = selectedRec?.recording_id || null

  const loadAll = async () => {
    try {
      const liveParams = { source_type: 'live', ...(camFilter ? { camera_id: camFilter } : {}) }
      const [cRes, liveRes, impRes, pRes, iRes] = await Promise.all([
        api.cameras(),
        api.recordings(liveParams),
        api.importedVideos(),
        api.trackedPeople(
          selectedRec?.source_type === 'imported'
            ? { recording_id: selectedRec.recording_id }
            : (camFilter ? { camera_id: camFilter } : {})
        ),
        api.personInteractions(
          selectedRec?.source_type === 'imported'
            ? { recording_id: selectedRec.recording_id }
            : (camFilter ? { camera_id: camFilter } : {})
        ),
      ])
      setCams(cRes)
      const lives = liveRes.recordings || []
      const imps = impRes.videos || []
      setLiveRecordings(lives)
      setImportedVideos(imps)
      setPeople(pRes.people || [])
      setInteractions(iRes.interactions || [])

      const curId = selectedIdRef.current
      if (!curId) {
        const first = imps[0] || lives[0]
        if (first) {
          const detail = first.source_type === 'imported'
            ? await api.importedVideoDetail(first.recording_id)
            : await api.recording(first.recording_id)
          setSelectedRec(detail)
          if (detail.people?.[0]) setSelectedPersonUid(detail.people[0].person_uid)
        }
      } else {
        const isImp = imps.some((v) => v.recording_id === curId)
        const detail = isImp
          ? await api.importedVideoDetail(curId).catch(() => null)
          : await api.recording(curId).catch(() => null)
        if (detail) setSelectedRec(detail)
      }
    } catch (e) {
      setMsg(`Failed to load tracking memory: ${e.message}`)
    }
  }

  useEffect(() => {
    loadAll()
    const poll = setInterval(loadAll, 2500)
    return () => clearInterval(poll)
  }, [camFilter, selectedRec?.recording_id])

  useEffect(() => {
    if (!selectedPersonUid) {
      setTimeline(null)
      return
    }
    api.personTimeline(selectedPersonUid)
      .then(setTimeline)
      .catch(() => setTimeline(null))
  }, [selectedPersonUid])

  useEffect(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (!playing || !selectedRec) return
    const dur = Math.max(0.5, Number(selectedRec.duration_s || 0))
    timerRef.current = setInterval(() => {
      setPlayOffset((prev) => {
        const next = prev + 0.25
        if (next >= dur) {
          setPlaying(false)
          return dur
        }
        return Number(next.toFixed(2))
      })
    }, 250)
    return () => {
      if (timerRef.current) clearInterval(timerRef.current)
    }
  }, [playing, selectedRec?.recording_id, selectedRec?.duration_s])

  const selectRecording = async (recId, sourceType = 'live') => {
    setPlaying(false)
    setPlayOffset(0)
    setVideoSearchRes(null)
    try {
      const detail = sourceType === 'imported'
        ? await api.importedVideoDetail(recId)
        : await api.recording(recId)
      setSelectedRec(detail)
      const firstPerson = detail.people?.[0]
      setSelectedPersonUid(firstPerson ? firstPerson.person_uid : null)
    } catch (e) {
      setMsg(`Could not load video: ${e.message}`)
    }
  }

  const liveCameras = cams.filter((c) => !String(c.camera_id).startsWith('imp_'))
  const targetCameraId = camFilter || liveCameras[0]?.camera_id || 'cam_01'
  const activeRecOnTarget = liveRecordings.find(
    (r) => r.camera_id === targetCameraId && r.status === 'recording'
  )

  const handleStartRec = async () => {
    setBusy(true); setMsg(null)
    try {
      const rec = await api.startRecording(targetCameraId)
      setMsg(`Live recording started: ${rec.recording_id} on ${targetCameraId}`)
      await loadAll()
      await selectRecording(rec.recording_id, 'live')
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Start failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleStopRec = async () => {
    setBusy(true); setMsg(null)
    try {
      const rec = await api.stopRecording(targetCameraId, activeRecOnTarget?.recording_id)
      setMsg(`Live recording saved: ${rec.recording_id} (${rec.frame_count} frames, ${rec.duration_s}s)`)
      await loadAll()
      await selectRecording(rec.recording_id, 'live')
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Stop failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleDeleteLiveRec = async (recId) => {
    if (!window.confirm(`Permanently delete local live recording ${recId}?`)) return
    setBusy(true); setMsg(null)
    try {
      await api.deleteRecording(recId, false)
      setMsg(`Deleted live recording ${recId}`)
      if (selectedRec?.recording_id === recId) {
        setSelectedRec(null); setPlaying(false)
      }
      await loadAll()
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Delete failed (check X-Echo-Key): ${e.message}`)
    }
    setBusy(false)
  }

  // Historical Video actions
  const handleUploadVideo = async (e) => {
    e.preventDefault()
    if (!uploadFile) { setMsg('Select an MP4, AVI, MOV, or MKV file first.'); return }
    setUploading(true); setUploadPct(0); setMsg(null)
    try {
      const fd = new FormData()
      fd.append('file', uploadFile)
      if (impCamName.trim()) fd.append('camera_name', impCamName.trim())
      if (impZoneName.trim()) fd.append('zone_name', impZoneName.trim())
      if (impCaptureDt.trim()) fd.append('capture_ts', impCaptureDt.trim())
      fd.append('auto_process', 'true')
      if (impProcessFps.trim()) fd.append('process_fps', impProcessFps.trim())

      const rec = await api.uploadHistoricalVideo(fd, setUploadPct)
      setMsg(`Uploaded & queued ${rec.recording_id} (${rec.original_filename})`)
      setUploadFile(null)
      await loadAll()
      await selectRecording(rec.recording_id, 'imported')
      if (onDataChanged) onDataChanged()
    } catch (err) {
      setMsg(`Upload failed: ${err.message}`)
    }
    setUploading(false)
  }

  const handleReprocess = async (recId, force = false) => {
    setBusy(true); setMsg(null)
    try {
      await api.processImportedVideo(recId, {
        process_fps: Number(impProcessFps) || 2.0,
        force,
      })
      setMsg(`Processing started for ${recId}`)
      await loadAll()
    } catch (e) {
      setMsg(`Process failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleCancelImport = async (recId) => {
    setBusy(true); setMsg(null)
    try {
      await api.cancelImportedVideo(recId)
      setMsg(`Cancelled processing for ${recId}`)
      await loadAll()
    } catch (e) {
      setMsg(`Cancel failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleDeleteImport = async (recId) => {
    if (!window.confirm(`Permanently delete imported video ${recId} and all its isolated observations & tracks?`)) return
    setBusy(true); setMsg(null)
    try {
      await api.deleteImportedVideo(recId)
      setMsg(`Deleted imported video ${recId} and isolated session records.`)
      if (selectedRec?.recording_id === recId) {
        setSelectedRec(null); setPlaying(false); setVideoSearchRes(null)
      }
      await loadAll()
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Delete failed (check X-Echo-Key): ${e.message}`)
    }
    setBusy(false)
  }

  const runVideoSearch = async (qOverride = null) => {
    if (!selectedRec || selectedRec.source_type !== 'imported') return
    const q = qOverride ?? videoQuery
    if (!q.trim()) return
    setVideoQuery(q)
    setVideoSearchBusy(true)
    try {
      const res = await api.searchImportedVideo(selectedRec.recording_id, q)
      setVideoSearchRes(res)
    } catch (e) {
      setVideoSearchRes({ answer: `Search error: ${e.message}`, results: [] })
    }
    setVideoSearchBusy(false)
  }

  const jumpToOffset = async (offsetS, recId = null, sourceType = null) => {
    setPlaying(false)
    if (recId && (!selectedRec || selectedRec.recording_id !== recId)) {
      const st = sourceType || (importedVideos.some((v) => v.recording_id === recId) ? 'imported' : 'live')
      await selectRecording(recId, st)
    }
    setPlayOffset(Math.max(0, Number(offsetS || 0)))
  }

  const currentPts = useMemo(() => {
    if (!timeline?.points?.length) return { path: [], active: null }
    const pts = timeline.points
    const recStart = selectedRec?.start_ts || 0
    const targetTs = recStart + playOffset
    let closest = pts[0]
    let bestDiff = Math.abs(pts[0].ts - targetTs)
    for (const p of pts) {
      const d = Math.abs(p.ts - targetTs)
      if (d < bestDiff) {
        bestDiff = d
        closest = p
      }
    }
    return { path: pts, active: bestDiff <= 2.5 ? closest : null }
  }, [timeline, playOffset, selectedRec?.start_ts])

  const overlayDetections = useMemo(() => {
    const observations = selectedRec?.observations || []
    if (!observations.length) return []
    let closest = observations[0]
    let bestDiff = Math.abs((closest.video_offset_s ?? 0) - playOffset)
    for (const observation of observations) {
      const offset = observation.video_offset_s ?? 0
      const diff = Math.abs(offset - playOffset)
      if (diff < bestDiff) {
        bestDiff = diff
        closest = observation
      }
    }
    if (bestDiff > 1.0) return []
    return (closest.objects || []).filter((object) =>
      Array.isArray(object.bbox) && object.bbox.length >= 4
    )
  }, [selectedRec?.observations, playOffset])

  const frameUrl = selectedRec
    ? `/api/recordings/${encodeURIComponent(selectedRec.recording_id)}/frame?t=${playOffset.toFixed(2)}`
    : null

  const isSelectedImported = selectedRec?.source_type === 'imported'

  return (
    <div>
      <div className="card" style={{ marginBottom: 16, borderColor: 'var(--accent2)' }}>
        <strong>Privacy &amp; Safety</strong>
        <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>
          ECHO assigns camera-session-local tracking IDs (<code>Person #1</code>, <code>Person #2</code>) from YOLO + ByteTrack.
          Imported videos run in isolated per-video sessions — no facial recognition, no identity inference, and no cross-video/cross-camera identity merging.
        </p>
      </div>

      {/* Live Controls Bar */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
          <span className="section-title" style={{ margin: 0 }}>LIVE RECORDINGS · Controls</span>
          <select
            value={camFilter}
            onChange={(e) => setCamFilter(e.target.value)}
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px' }}
          >
            <option value="">All / default ({liveCameras[0]?.camera_id || 'cam_01'})</option>
            {liveCameras.map((c) => (
              <option key={c.camera_id} value={c.camera_id}>{c.name} ({c.camera_id})</option>
            ))}
          </select>

          {!activeRecOnTarget ? (
            <button className="btn" onClick={handleStartRec} disabled={busy}>
              ● Start Live Recording ({targetCameraId})
            </button>
          ) : (
            <button
              className="btn"
              style={{ background: '#ff5a5a', color: '#fff' }}
              onClick={handleStopRec}
              disabled={busy}
            >
              ■ Stop Live Recording ({activeRecOnTarget.frame_count} frames)
            </button>
          )}

          <div style={{ marginLeft: 'auto', display: 'flex', gap: 8, alignItems: 'center' }}>
            <label className="muted" style={{ fontSize: 12 }}>API Key (X-Echo-Key):</label>
            <input
              type="password"
              value={echoKey}
              onChange={(e) => { setKeyState(e.target.value); setEchoKey(e.target.value) }}
              style={{ width: 120, background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 6, padding: '4px 8px', fontSize: 12 }}
            />
          </div>
        </div>
        {msg && <div className="muted" style={{ marginTop: 8, fontSize: 12 }}>{msg}</div>}
      </div>

      {/* Historical Videos Upload & List */}
      <div className="card" style={{ marginBottom: 16, borderColor: 'var(--accent)' }}>
        <h3 style={{ marginBottom: 10 }}>
          HISTORICAL VIDEOS · Import &amp; Isolated Analysis{' '}
          <span className="badge type">IMPORTED VIDEOS</span>
        </h3>
        <form onSubmit={handleUploadVideo} style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', marginBottom: 12 }}>
          <input
            type="file"
            accept=".mp4,.avi,.mov,.mkv,video/mp4,video/x-msvideo,video/quicktime,video/x-matroska"
            onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
            style={{ fontSize: 12 }}
          />
          <input
            type="text"
            placeholder="Camera name (e.g. Lab Cam)"
            value={impCamName}
            onChange={(e) => setImpCamName(e.target.value)}
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 170 }}
          />
          <input
            type="text"
            placeholder="Location / zone (e.g. Desk)"
            value={impZoneName}
            onChange={(e) => setImpZoneName(e.target.value)}
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 160 }}
          />
          <input
            type="text"
            placeholder="Capture ISO time (optional)"
            value={impCaptureDt}
            onChange={(e) => setImpCaptureDt(e.target.value)}
            title="Optional original capture date/time (e.g. 2026-12-01T14:30:00Z). Leave blank to use relative video timeline."
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 190 }}
          />
          <input
            type="number"
            step="0.5"
            min="0.5"
            max="15"
            value={impProcessFps}
            onChange={(e) => setImpProcessFps(e.target.value)}
            title="Processing FPS"
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 72 }}
          />
          <button className="btn" type="submit" disabled={uploading || busy}>
            {uploading ? `Uploading ${uploadPct}%…` : 'Upload & Process Video'}
          </button>
        </form>

        {uploading && (
          <div style={{ marginBottom: 10 }}>
            <div className="muted" style={{ fontSize: 12 }}>Uploading: {uploadPct}%</div>
            <div style={{ height: 6, background: 'var(--panel2)', borderRadius: 4, overflow: 'hidden', marginTop: 4 }}>
              <div style={{ width: `${uploadPct}%`, height: '100%', background: 'var(--accent)' }} />
            </div>
          </div>
        )}

        {importedVideos.length === 0 ? (
          <div className="empty">No historical videos imported yet. Supported formats: MP4, AVI, MOV, MKV.</div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 300, overflowY: 'auto' }}>
            {importedVideos.map((v) => {
              const activeProc = v.processing_status === 'queued' || v.processing_status === 'processing'
              return (
                <div
                  key={v.recording_id}
                  className={'tl-row' + (selectedRec?.recording_id === v.recording_id ? ' selected' : '')}
                  style={{
                    cursor: 'pointer',
                    borderColor: selectedRec?.recording_id === v.recording_id ? 'var(--accent)' : undefined,
                  }}
                  onClick={() => selectRecording(v.recording_id, 'imported')}
                >
                  <div style={{ flex: 1 }}>
                    <div>
                      <span className="badge" style={{ color: 'var(--accent2)' }}>IMPORTED VIDEO</span>
                      <strong>{v.original_filename || v.recording_id}</strong>{' '}
                      <span className="badge type">{v.processing_status}</span>
                      <span className="badge">{Math.round(v.processing_progress || 0)}%</span>
                      {v.zone_name && <span className="badge">{v.zone_name}</span>}
                    </div>
                    <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                      {v.recording_id} · Camera: {v.camera_name} · {v.width}×{v.height} @ {v.fps}fps · {v.duration_s}s ·{' '}
                      {v.capture_ts ? `Captured ${fmtTime(v.capture_ts)}` : 'Capture time unprovided (relative timeline)'} · Imported {fmtTime(v.import_ts)}
                    </div>
                    {activeProc && (
                      <div style={{ height: 5, background: 'var(--panel2)', borderRadius: 4, overflow: 'hidden', marginTop: 6 }}>
                        <div style={{ width: `${v.processing_progress || 0}%`, height: '100%', background: 'var(--accent)' }} />
                      </div>
                    )}
                    {v.processing_error && (
                      <div style={{ color: '#ff7b7b', fontSize: 12, marginTop: 4 }}>
                        Error: {v.processing_error}
                      </div>
                    )}
                    {v.analysis_summary && v.analysis_summary.extraction_status && (
                      <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                        Analysis: {v.analysis_summary.total_frames_processed || 0} frames ·{' '}
                        {v.analysis_summary.total_detections || 0} detections ·{' '}
                        {v.analysis_summary.person_tracks || 0} person tracks ·{' '}
                        {v.analysis_summary.object_tracks || 0} object tracks ·{' '}
                        {v.analysis_summary.observation_count || 0} observations ·{' '}
                        {v.analysis_summary.evidence_count || 0} evidence frames
                        {v.analysis_summary.extraction_status === 'NO_USEFUL_DETECTIONS'
                          ? ' · No usable detections found'
                          : ''}
                      </div>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }} onClick={(e) => e.stopPropagation()}>
                    {activeProc ? (
                      <button className="chip" onClick={() => handleCancelImport(v.recording_id)}>Cancel</button>
                    ) : (
                      <button
                        className="chip"
                        onClick={() => handleReprocess(v.recording_id, v.processing_status === 'completed')}
                      >
                        {v.processing_status === 'completed' ? 'Reprocess' : 'Process'}
                      </button>
                    )}
                    {v.video_url && <a href={v.video_url} download className="chip">Download</a>}
                    <button className="chip" onClick={() => handleDeleteImport(v.recording_id)}>Delete</button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Live Recordings list + Synchronized Video Player */}
      <div className="grid2">
        <div className="card">
          <h3>
            LIVE RECORDINGS ({liveRecordings.length}){' '}
            <span className="badge">LIVE RECORDINGS</span>
          </h3>
          {liveRecordings.length === 0 ? (
            <div className="empty">No live webcam recordings yet.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 360, overflowY: 'auto' }}>
              {liveRecordings.map((r) => (
                <div
                  key={r.recording_id}
                  className={'tl-row' + (selectedRec?.recording_id === r.recording_id ? ' selected' : '')}
                  style={{ cursor: 'pointer', borderColor: selectedRec?.recording_id === r.recording_id ? 'var(--accent)' : undefined }}
                  onClick={() => selectRecording(r.recording_id, 'live')}
                >
                  <div style={{ flex: 1 }}>
                    <div>
                      <span className="badge">LIVE RECORDING</span>
                      <strong>{r.recording_id}</strong>{' '}
                      <span className="badge type">{r.status}</span>
                      <span className="badge">{r.camera_id}</span>
                    </div>
                    <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                      {fmtTime(r.start_ts)} · {r.duration_s}s · {r.frame_count} frames
                    </div>
                  </div>
                  {r.video_url && (
                    <a href={r.video_url} download className="chip" onClick={(e) => e.stopPropagation()}>MP4</a>
                  )}
                  <button
                    className="chip"
                    onClick={(e) => { e.stopPropagation(); handleDeleteLiveRec(r.recording_id) }}
                  >
                    Delete
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>
            Synchronized Video Playback{' '}
            {selectedRec && (
              <>
                · {selectedRec.recording_id}{' '}
                <span className="badge">{isSelectedImported ? 'IMPORTED VIDEO' : 'LIVE RECORDING'}</span>
              </>
            )}
          </h3>
          {!selectedRec ? (
            <div className="empty">Select a live recording or imported video to scrub frames synchronized with timelines.</div>
          ) : (
            <div>
              <div style={{ position: 'relative', background: '#000', borderRadius: 10, overflow: 'hidden' }}>
                {selectedRec.frame_count > 0 ? (
                  <img
                    src={frameUrl}
                    alt={`Video ${selectedRec.recording_id} @ ${playOffset}s`}
                    style={{ width: '100%', display: 'block' }}
                  />
                ) : (
                  <div className="empty">Video has 0 captured frames yet.</div>
                )}

                {showOverlay && selectedRec.frame_count > 0 && currentPts.path.length > 0 && (
                  <svg
                    viewBox={`0 0 ${selectedRec.width || 640} ${selectedRec.height || 360}`}
                    style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
                  >
                    {overlayDetections.map((object, index) => (
                      <g key={`${object.object_class || 'object'}-${index}`}>
                        <rect
                          x={object.bbox[0]}
                          y={object.bbox[1]}
                          width={object.bbox[2]}
                          height={object.bbox[3]}
                          fill="rgba(80,160,255,0.06)"
                          stroke="#50a2ff"
                          strokeWidth="2"
                        />
                        <text
                          x={object.bbox[0]}
                          y={Math.max(12, object.bbox[1] - 4)}
                          fill="#ffffff"
                          stroke="#111827"
                          strokeWidth="3"
                          paintOrder="stroke"
                          fontSize="14"
                        >
                          {(object.label || object.object_class || 'object')}
                          {object.confidence != null ? ` ${Number(object.confidence).toFixed(2)}` : ''}
                        </text>
                      </g>
                    ))}
                    <polyline
                      fill="none"
                      stroke="#50f08c"
                      strokeWidth="2.5"
                      strokeDasharray="4 3"
                      points={currentPts.path.map((p) => `${p.centroid[0]},${p.centroid[1]}`).join(' ')}
                    />
                    {currentPts.active && (
                      <>
                        <rect
                          x={currentPts.active.bbox[0]}
                          y={currentPts.active.bbox[1]}
                          width={currentPts.active.bbox[2]}
                          height={currentPts.active.bbox[3]}
                          fill="none"
                          stroke="#5aa2ff"
                          strokeWidth="2.5"
                        />
                        <circle
                          cx={currentPts.active.centroid[0]}
                          cy={currentPts.active.centroid[1]}
                          r="5"
                          fill="#ffb454"
                        />
                      </>
                    )}
                  </svg>
                )}
              </div>

              <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginTop: 10 }}>
                <button
                  className="btn"
                  style={{ padding: '6px 14px' }}
                  onClick={() => setPlaying((p) => !p)}
                  disabled={!selectedRec.frame_count}
                >
                  {playing ? '❚❚ Pause' : '▶ Play'}
                </button>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0.1, Number(selectedRec.duration_s || 0))}
                  step={0.25}
                  value={Math.min(playOffset, Number(selectedRec.duration_s || 0))}
                  onChange={(e) => { setPlaying(false); setPlayOffset(Number(e.target.value)) }}
                  style={{ flex: 1 }}
                />
                <span className="muted" style={{ fontFamily: 'var(--mono)', fontSize: 12 }}>
                  {playOffset.toFixed(2)}s / {Number(selectedRec.duration_s || 0).toFixed(2)}s
                </span>
                <label style={{ fontSize: 12 }} className="muted">
                  <input
                    type="checkbox"
                    checked={showOverlay}
                    onChange={(e) => setShowOverlay(e.target.checked)}
                    style={{ marginRight: 4 }}
                  />
                  Trajectory
                </label>
              </div>
              <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                Timeline position: {fmtCaptureTime(selectedRec.start_ts + playOffset, selectedRec)}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Search within selected Imported Video */}
      {isSelectedImported && (
        <div className="card" style={{ marginTop: 16 }}>
          <h3>Search Within Selected Imported Video · {selectedRec.original_filename || selectedRec.recording_id}</h3>
          <div style={{ display: 'flex', gap: 10, marginBottom: 10 }}>
            <input
              value={videoQuery}
              onChange={(e) => setVideoQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && runVideoSearch()}
              placeholder='e.g. "What objects appeared in this video?" or "Where was the backpack last observed?"'
              style={{ flex: 1, background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 10, padding: '10px 14px' }}
            />
            <button className="btn" onClick={() => runVideoSearch()} disabled={videoSearchBusy}>
              {videoSearchBusy ? 'Searching…' : 'Search Video'}
            </button>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 10 }}>
            {IMPORT_SEARCH_EXAMPLES.map((ex) => (
              <span key={ex} className="chip" onClick={() => runVideoSearch(ex)}>{ex}</span>
            ))}
          </div>
          {videoSearchRes && (
            <div style={{ background: 'var(--panel2)', padding: 12, borderRadius: 10 }}>
              <div>
                {videoSearchRes.provenance && <span className="badge type">{videoSearchRes.provenance}</span>}
                <span>{videoSearchRes.answer}</span>
              </div>
              {videoSearchRes.results?.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
                  {videoSearchRes.results.map((r, i) => (
                    <div key={i} className="tl-row">
                      <div style={{ flex: 1, fontSize: 13 }}>{r.description}</div>
                      {r.video_offset_s != null && (
                        <button
                          className="chip"
                          onClick={() => jumpToOffset(r.video_offset_s, selectedRec.recording_id, 'imported')}
                        >
                          Jump @ {Number(r.video_offset_s).toFixed(1)}s
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Tracked People & Timeline */}
      <div className="grid2" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Tracked People ({people.length})</h3>
          {people.length === 0 ? (
            <div className="empty">No tracked people stored for this scope yet.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 360, overflowY: 'auto' }}>
              {people.map((p) => (
                <div
                  key={p.person_uid}
                  className="tl-row"
                  style={{ cursor: 'pointer', borderColor: selectedPersonUid === p.person_uid ? 'var(--accent)' : undefined }}
                  onClick={() => setSelectedPersonUid(p.person_uid)}
                >
                  <div style={{ flex: 1 }}>
                    <div>
                      <strong>{p.person_label}</strong>{' '}
                      <span className="badge type">{p.status}</span>
                      <span className="badge">{p.camera_id}</span>
                      {p.reassociation_count > 0 && (
                        <span className="badge">occlusion recovered ×{p.reassociation_count}</span>
                      )}
                    </div>
                    <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                      {fmtCaptureTime(p.first_seen_ts, selectedRec)} → {fmtCaptureTime(p.last_seen_ts, selectedRec)} · {p.visible_duration_s}s · ~{p.distance_px}px
                      {p.zones_visited?.length > 0 && ` · zones: ${p.zones_visited.join(' → ')}`}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>Person Movement Timeline {timeline ? `· ${timeline.person.person_label}` : ''}</h3>
          {!timeline ? (
            <div className="empty">Select a tracked person to view entry, movement, visibility intervals, and exit timestamps.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 360, overflowY: 'auto' }}>
              {timeline.timeline_events.map((ev, idx) => (
                <div key={idx} className="tl-row">
                  <div style={{ flex: 1 }}>
                    <span className="badge">{ev.kind}</span>
                    <div style={{ fontSize: 13, marginTop: 4 }}>{ev.summary}</div>
                  </div>
                  {ev.video_offset_s != null && timeline.recording && (
                    <button
                      className="chip"
                      onClick={() => jumpToOffset(ev.video_offset_s, timeline.recording.recording_id)}
                    >
                      Jump @ {ev.video_offset_s}s
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Imported Video Observations summary */}
      {isSelectedImported && selectedRec?.observations?.length > 0 && (
        <div className="card" style={{ marginTop: 16 }}>
          <h3>Imported Video Object Observations ({selectedRec.observations.length})</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 260, overflowY: 'auto' }}>
            {selectedRec.observations.slice(0, 30).map((obs) => (
              <div key={obs.observation_id} className="tl-row">
                <div style={{ flex: 1, fontSize: 13 }}>
                  <span className="badge">{fmtCaptureTime(obs.ts, selectedRec)}</span>
                  {(obs.objects || []).map((o) => `${o.label || o.object_class} (${o.confidence})`).join(', ')}
                </div>
                {obs.video_offset_s != null && (
                  <button
                    className="chip"
                    onClick={() => jumpToOffset(obs.video_offset_s, selectedRec.recording_id, 'imported')}
                  >
                    Jump @ {Number(obs.video_offset_s).toFixed(1)}s
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="card" style={{ marginTop: 16 }}>
        <h3>Object Interactions (Conservative · Unverified)</h3>
        <p className="muted" style={{ fontSize: 12, marginBottom: 10 }}>
          Co-locations supported by multi-frame visual proximity/overlap. Proximity alone never implies pickup, carrying, or placement.
        </p>
        {interactions.length === 0 ? (
          <div className="empty">No sustained person-object co-locations recorded.</div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {interactions.map((inter) => (
              <div key={inter.interaction_id} className="tl-row">
                <div style={{ flex: 1 }}>
                  <div>
                    <strong>{inter.person_label}</strong> ↔ <strong>{inter.object_class}</strong>{' '}
                    <span className="badge">{inter.relation_label}</span>
                    <span className="badge" style={{ color: 'var(--warn)' }}>{inter.verification_status}</span>
                  </div>
                  <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                    {inter.evidence_note}
                  </div>
                </div>
                {inter.video_offset_s != null && inter.recording_id && (
                  <button
                    className="chip"
                    onClick={() => jumpToOffset(inter.video_offset_s, inter.recording_id)}
                  >
                    Inspect @ {inter.video_offset_s}s
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
