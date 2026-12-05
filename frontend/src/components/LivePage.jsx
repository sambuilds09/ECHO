import { useEffect, useState } from 'react'
import { api, fmtTime } from '../api'

function CameraCard({ c, onLearned }) {
  const live = c.live || {}
  const meta = live.meta || {}
  const streaming = !!c.stream_url
  const reconnecting = ['reconnecting', 'stale'].includes(live.status)
  const [learning, setLearning] = useState(false)
  const [learnedMsg, setLearnedMsg] = useState(null)
  const [recBusy, setRecBusy] = useState(false)

  const toggleRecording = async () => {
    setRecBusy(true); setLearnedMsg(null)
    try {
      if (c.active_recording_id) {
        const res = await api.stopRecording(c.camera_id, c.active_recording_id)
        setLearnedMsg(`Recording saved (${res.frame_count} frames, ${res.duration_s}s)`)
      } else {
        const res = await api.startRecording(c.camera_id)
        setLearnedMsg(`Recording started (${res.recording_id})`)
      }
      if (onLearned) onLearned()
    } catch (e) {
      setLearnedMsg(`Recording error: ${e.message}`)
    }
    setRecBusy(false)
  }

  const learnNow = async () => {
    setLearning(true); setLearnedMsg(null)
    try {
      const bl = await api.learnBaseline({
        camera_id: c.camera_id,
        name: `${c.name} Setup`,
      })
      setLearnedMsg(`Learned baseline (${bl.objects.length} objects)`)
      if (onLearned) onLearned()
    } catch (e) {
      setLearnedMsg(`Learn failed: ${e.message}`)
    }
    setLearning(false)
  }

  return (
    <div className="card">
      <h3>
        <span className={'status-dot' + (live.live ? '' : ' bad')} />
        {c.name} <span className="muted">· {c.camera_id}</span>
        <span className={'mode-badge' + (c.mode === 'model' ? ' model' : '')}
              style={{ float: 'right' }}>
          {c.mode === 'model' ? 'MODEL' : 'DEMO'}
        </span>
      </h3>

      {streaming ? (
        <img className="cam-img" src={c.stream_url} alt={c.name} />
      ) : c.snapshot_url ? (
        <div style={{ position: 'relative' }}>
          <img className="cam-img" src={`${c.snapshot_url}?t=${Date.now()}`} alt={c.name} />
          {reconnecting && (
            <div className="cam-overlay">🔴 Camera signal lost — reconnecting…</div>
          )}
        </div>
      ) : (
        <div className="empty">
          {reconnecting ? '🔴 Camera disconnected — reconnecting…' : 'no signal yet'}
        </div>
      )}

      <div className="cam-telemetry">
        <span>{live.status || 'no_signal'}</span>
        {meta.measured_fps != null && <span>{meta.measured_fps} fps</span>}
        {meta.resolution && <span>{meta.resolution}</span>}
        {meta.source && <span className="muted">src: {meta.source}</span>}
        {live.frame_age_s != null && <span className="muted">frame {live.frame_age_s}s ago</span>}
      </div>

      {meta.detections?.length > 0 && (
        <div className="det-chips">
          {meta.detections.slice(0, 8).map((d, i) => (
            <span key={i} className="chip det-chip">
              {d.person_label || `${d.class} #${d.track_id}`} · {d.confidence}
            </span>
          ))}
        </div>
      )}

      {c.last_event_desc && (
        <div className="cam-lastevent">
          <strong>last event · {fmtTime(c.last_event_ts)}</strong><br />
          {c.last_event_desc}
        </div>
      )}
      <div className="muted" style={{ marginTop: 8, fontSize: 12 }}>
        {c.location_desc} · {c.event_count} events remembered from this camera
      </div>
      <div style={{ marginTop: 10, display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
        <button className="btn sm sec" onClick={learnNow} disabled={learning}>
          {learning ? 'Learning…' : 'Learn This Setup'}
        </button>
        <button
          className="btn sm"
          style={c.active_recording_id ? { background: '#ff5a5a', color: '#fff' } : undefined}
          onClick={toggleRecording}
          disabled={recBusy}
        >
          {c.active_recording_id ? '■ Stop Recording' : '● Start Recording'}
        </button>
        {learnedMsg && <span className="muted" style={{ fontSize: 12 }}>{learnedMsg}</span>}
      </div>
    </div>
  )
}

export default function LivePage() {
  const [cams, setCams] = useState([])
  const [error, setError] = useState(false)

  const load = () => api.cameras()
    .then(c => { setCams(c); setError(false) })
    .catch(() => setError(true))

  useEffect(() => {
    load()
    const t = setInterval(load, 4000)
    return () => clearInterval(t)
  }, [])

  return (
    <div>
      <div className="section-title">Live view</div>
      {error && <div className="empty">backend unreachable — retrying…</div>}
      <div className="grid2">
        {cams.map(c => <CameraCard key={c.camera_id} c={c} onLearned={load} />)}
      </div>
    </div>
  )
}
