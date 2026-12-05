import { useEffect, useState } from 'react'
import { api, fmtTime } from '../api'

export default function StatusPage() {
  const [s, setS] = useState(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const load = () => api.status()
      .then(x => { setS(x); setFailed(false) })
      .catch(() => setFailed(true))
    load()
    const t = setInterval(load, 5000)
    return () => clearInterval(t)
  }, [])

  if (failed || !s) return <div className="empty">backend unreachable — retrying…</div>

  const ok = (v) => String(v).startsWith('ok')

  return (
    <div>
      <div className="section-title">
        System status
        <span className={'mode-badge' + (s.demo_mode ? '' : ' model')} style={{ marginLeft: 12 }}>
          detector: {s.detector_mode}
        </span>
      </div>
      <div className="statgrid">
        <div className="stat"><div className="num">{s.counts.events ?? '—'}</div><div className="lbl">events remembered</div></div>
        <div className="stat"><div className="num">{s.counts.observations ?? '—'}</div><div className="lbl">observations</div></div>
        <div className="stat"><div className="num">{s.counts.baselines ?? '—'}</div><div className="lbl">baselines learned</div></div>
        <div className="stat"><div className="num">{s.counts.active_alerts ?? '—'}</div><div className="lbl">active alerts</div></div>
      </div>
      <div className="statgrid">
        <div className="stat"><div className="num">{s.counts.tracks ?? '—'}</div><div className="lbl">object tracks</div></div>
        <div className="stat"><div className="num">{s.counts.physical_objects ?? '—'}</div><div className="lbl">persistent objects</div></div>
        <div className="stat"><div className="num">{s.counts.graph_nodes ?? '—'}</div><div className="lbl">graph nodes</div></div>
        <div className="stat"><div className="num">{s.counts.graph_edges ?? '—'}</div><div className="lbl">graph edges</div></div>
      </div>
      <div className="grid2">
        <div className="card">
          <h3>Components</h3>
          <dl className="kv">
            <dt>API</dt><dd><span className="status-dot" />ok</dd>
            <dt>Relational DB</dt><dd><span className={'status-dot' + (ok(s.db) ? '' : ' bad')} />{s.db}</dd>
            <dt>Vector store</dt><dd><span className={'status-dot' + (ok(s.vector_store.status) ? '' : ' bad')} />{s.vector_store.backend} · {s.vector_store.vectors ?? '?'} vectors</dd>
            <dt>Embedder</dt><dd>{s.embedder}</dd>
            <dt>Event model</dt><dd>
              <span className={'status-dot' + (s.event_model?.available ? '' : ' bad')} />
              {s.event_model?.available
                ? `echo_event_model (${s.event_model.version}, threshold ${s.event_model.threshold})`
                : 'unavailable — deterministic rules only'}
            </dd>
            <dt>Detector mode</dt><dd>{s.detector_mode}{s.demo_mode ? ' (simulated observations)' : ' (live YOLO inference)'}</dd>
          </dl>
        </div>
        <div className="card">
          <h3>Grounding guarantee</h3>
          <p className="muted" style={{ lineHeight: 1.6 }}>
            Every answer ECHO returns is retrieved from this stored event memory and
            carries a <code>grounded_on</code> event ID with frame evidence.
            If no matching event exists, ECHO says so — it never invents an answer.
          </p>
        </div>
      </div>
      <div className="card" style={{ marginTop: 16 }}>
        <h3>Cameras</h3>
        <table className="statustable">
          <thead><tr><th>camera</th><th>name</th><th>mode</th><th>state</th><th>fps</th><th>resolution</th><th>last event</th></tr></thead>
          <tbody>
            {s.cameras.map(c => (
              <tr key={c.camera_id}>
                <td style={{ fontFamily: 'var(--mono)' }}>{c.camera_id}</td>
                <td>{c.name}</td>
                <td>{c.mode}</td>
                <td><span className={'status-dot' + (c.online ? '' : ' bad')} />{c.live_status || (c.online ? 'ok' : 'offline')}</td>
                <td>{c.fps ?? '—'}</td>
                <td>{c.resolution ?? '—'}</td>
                <td>{fmtTime(c.last_event_ts)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
