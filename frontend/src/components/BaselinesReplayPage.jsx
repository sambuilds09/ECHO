import { useEffect, useState } from 'react'
import { api, fmtTime } from '../api'

function DiffSummary({ diff }) {
  if (!diff) return null
  return (
    <div style={{ marginTop: 12 }}>
      <div className="finding">
        <span className="prov-badge prov-observed">OBSERVED</span>
        <span>{diff.summary}</span>
      </div>

      {(diff.before?.snapshot_url || diff.after?.snapshot_url) && (
        <div className="diff-grid">
          <div className="diff-box">
            <div className="muted" style={{ fontSize: 12 }}>
              BEFORE · {fmtTime(diff.before?.ts)}
            </div>
            {diff.before?.snapshot_url
              ? <img src={diff.before.snapshot_url} alt="before snapshot" />
              : <div className="empty" style={{ padding: 20 }}>No snapshot stored</div>}
          </div>
          <div className="diff-box">
            <div className="muted" style={{ fontSize: 12 }}>
              AFTER · {fmtTime(diff.after?.ts)}
            </div>
            {diff.after?.snapshot_url
              ? <img src={diff.after.snapshot_url} alt="after snapshot" />
              : <div className="empty" style={{ padding: 20 }}>No snapshot stored</div>}
          </div>
        </div>
      )}

      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', margin: '10px 0' }}>
        <span className="pill unchanged">unchanged: {diff.counts?.unchanged ?? 0}</span>
        <span className="pill moved">moved: {diff.counts?.moved ?? 0}</span>
        <span className="pill disappeared">disappeared: {diff.counts?.disappeared ?? 0}</span>
        <span className="pill appeared">appeared: {diff.counts?.appeared ?? 0}</span>
      </div>

      <table className="statustable">
        <thead>
          <tr><th>change</th><th>object</th><th>before</th><th>after</th><th>confidence</th></tr>
        </thead>
        <tbody>
          {(diff.moved || []).map((m, i) => (
            <tr key={'m' + i}>
              <td><span className="pill moved">MOVED</span></td>
              <td>{m.label}</td>
              <td>{m.before_zone || '—'} {m.before_bbox ? JSON.stringify(m.before_bbox) : ''}</td>
              <td>{m.after_zone || '—'} {m.after_bbox ? JSON.stringify(m.after_bbox) : ''} ({m.displacement_px}px)</td>
              <td>{m.before_confidence ?? '—'} → {m.after_confidence ?? '—'}</td>
            </tr>
          ))}
          {(diff.disappeared || []).map((d, i) => (
            <tr key={'d' + i}>
              <td><span className="pill disappeared">DISAPPEARED</span></td>
              <td>{d.label}</td>
              <td>{d.before_zone || '—'}</td>
              <td>absent</td>
              <td>{d.before_confidence ?? '—'}</td>
            </tr>
          ))}
          {(diff.appeared || []).map((a, i) => (
            <tr key={'a' + i}>
              <td><span className="pill appeared">APPEARED</span></td>
              <td>{a.label}</td>
              <td>absent</td>
              <td>{a.after_zone || '—'}</td>
              <td>{a.after_confidence ?? '—'}</td>
            </tr>
          ))}
          {(diff.unchanged || []).map((u, i) => (
            <tr key={'u' + i}>
              <td><span className="pill unchanged">MATCHED</span></td>
              <td>{u.label}</td>
              <td>{u.before_zone || '—'}</td>
              <td>{u.after_zone || '—'}</td>
              <td>{u.after_confidence ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function BaselinesReplayPage() {
  const [cameras, setCameras] = useState([])
  const [baselines, setBaselines] = useState([])
  const [observations, setObservations] = useState([])
  const [selectedBl, setSelectedBl] = useState(null)
  const [blDiff, setBlDiff] = useState(null)

  const [camId, setCamId] = useState('')
  const [blName, setBlName] = useState('Desk Setup')
  const [zoneName, setZoneName] = useState('desk')
  const [newObjClass, setNewObjClass] = useState('laptop')
  const [newObjColor, setNewObjColor] = useState('black')
  const [newObjLabel, setNewObjLabel] = useState('')

  const [obsA, setObsA] = useState('')
  const [obsB, setObsB] = useState('')
  const [replayRes, setReplayRes] = useState(null)

  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)

  const loadAll = async () => {
    try {
      const [c, b, o] = await Promise.all([
        api.cameras(),
        api.baselines(),
        api.observations({ limit: 50 }),
      ])
      setCameras(c)
      if (!camId && c.length > 0) setCamId(c[0].camera_id)
      setBaselines(b.baselines || [])
      setObservations(o.observations || [])
      if (selectedBl) {
        const refreshed = (b.baselines || []).find(x => x.baseline_id === selectedBl.baseline_id)
        setSelectedBl(refreshed || (b.baselines || [])[0] || null)
      } else if ((b.baselines || []).length > 0) {
        setSelectedBl(b.baselines[0])
      }
      setErr(null)
    } catch (e) {
      setErr(`Failed to load memory state: ${e.message}`)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadAll() }, [])

  const learnSetup = async () => {
    if (!camId) { setErr('Select or register a camera first.'); return }
    setBusy(true); setErr(null)
    try {
      const created = await api.learnBaseline({
        camera_id: camId,
        name: blName || `Setup (${camId})`,
        zone_name: zoneName || null,
        activate: true,
      })
      setSelectedBl(created)
      setBlDiff(null)
      await loadAll()
    } catch (e) {
      setErr(`Learn Setup failed: ${e.message}`)
    }
    setBusy(false)
  }

  const runBaselineCompare = async (blId) => {
    setBusy(true); setErr(null)
    try {
      setBlDiff(await api.compareBaseline(blId))
    } catch (e) {
      setErr(`Baseline comparison unavailable: ${e.message}`)
      setBlDiff(null)
    }
    setBusy(false)
  }

  const addObjectToBaseline = async () => {
    if (!selectedBl) return
    setBusy(true); setErr(null)
    try {
      const updated = await api.addBaselineObject(selectedBl.baseline_id, {
        object_class: newObjClass,
        color: newObjColor || null,
        label: newObjLabel || `${newObjColor ? newObjColor + ' ' : ''}${newObjClass}`,
        expected_zone: zoneName || selectedBl.zone_name || null,
      })
      setSelectedBl(updated)
      setNewObjLabel('')
      await loadAll()
    } catch (e) {
      setErr(`Could not add object: ${e.message}`)
    }
    setBusy(false)
  }

  const removeObjFromBaseline = async (rowId) => {
    if (!selectedBl) return
    setBusy(true)
    try {
      const updated = await api.deleteBaselineObject(selectedBl.baseline_id, rowId)
      setSelectedBl(updated)
      await loadAll()
    } catch (e) { setErr(e.message) }
    setBusy(false)
  }

  const activateBl = async (bl) => {
    setBusy(true)
    try {
      const updated = await api.updateBaseline(bl.baseline_id, { is_active: true })
      setSelectedBl(updated)
      await loadAll()
    } catch (e) { setErr(e.message) }
    setBusy(false)
  }

  const deleteBl = async (bl) => {
    setBusy(true)
    try {
      await api.deleteBaseline(bl.baseline_id)
      if (selectedBl?.baseline_id === bl.baseline_id) setSelectedBl(null)
      setBlDiff(null)
      await loadAll()
    } catch (e) { setErr(e.message) }
    setBusy(false)
  }

  const runReplay = async () => {
    setBusy(true); setErr(null)
    try {
      const body = { camera_id: camId || null }
      if (obsA && obsB) { body.obs_a_id = obsA; body.obs_b_id = obsB }
      setReplayRes(await api.replayDiff(body))
    } catch (e) {
      setErr(`Reality Replay failed: ${e.message}`)
    }
    setBusy(false)
  }

  if (loading) return <div className="empty">Loading Adaptive Physical World Memory…</div>

  return (
    <div>
      <div className="hero" style={{ marginBottom: 16 }}>
        <h1>Adaptive Memory &amp; <em>Reality Replay</em></h1>
        <p>Learn room/desk baselines, edit expected objects, compare against new observations, and replay scene changes with visual evidence.</p>
      </div>

      {err && <div className="error-banner">{err}</div>}

      {/* 1. Learn This Setup */}
      <div className="panel">
        <div className="panel-head">
          <h2>1. ADAPTIVE MEMORY — Learn This Setup</h2>
        </div>
        <div className="form-row">
          <select value={camId} onChange={e => setCamId(e.target.value)}>
            <option value="">select camera…</option>
            {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name} ({c.camera_id})</option>)}
          </select>
          <input value={blName} onChange={e => setBlName(e.target.value)} placeholder="Baseline name (e.g. Morning Desk)" />
          <input value={zoneName} onChange={e => setZoneName(e.target.value)} placeholder="Zone (e.g. desk)" />
          <button className="btn sm" onClick={learnSetup} disabled={busy || !camId}>
            {busy ? 'Capturing…' : 'Learn This Setup'}
          </button>
        </div>

        {baselines.length === 0 ? (
          <div className="muted" style={{ padding: '10px 0' }}>
            No baselines learned yet. Select a camera and click <strong>Learn This Setup</strong> to capture a baseline.
          </div>
        ) : (
          <div className="grid2" style={{ marginTop: 12 }}>
            <div>
              <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>Stored Baselines ({baselines.length})</div>
              {baselines.map(b => (
                <div key={b.baseline_id}
                     className={'result-row' + (selectedBl?.baseline_id === b.baseline_id ? ' selected' : '')}
                     style={{ marginBottom: 8 }}
                     onClick={() => { setSelectedBl(b); setBlDiff(null) }}>
                  {b.snapshot_url
                    ? <img className="result-thumb" src={b.snapshot_url} alt="" />
                    : <div className="result-thumb" />}
                  <div className="result-main">
                    <div>
                      <strong>{b.name}</strong>{' '}
                      {b.is_active && <span className="pill unchanged">ACTIVE</span>}
                    </div>
                    <div className="result-meta">
                      {b.camera_id} {b.zone_name ? `· ${b.zone_name}` : ''} · {b.objects.length} objects · {fmtTime(b.created_at_ts)}
                    </div>
                  </div>
                </div>
              ))}
            </div>

            {selectedBl && (
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <h3>{selectedBl.name}</h3>
                  <div style={{ display: 'flex', gap: 6 }}>
                    {!selectedBl.is_active && (
                      <button className="btn sm sec" onClick={() => activateBl(selectedBl)} disabled={busy}>Set Active</button>
                    )}
                    <button className="btn sm" onClick={() => runBaselineCompare(selectedBl.baseline_id)} disabled={busy}>
                      Compare Latest Observation
                    </button>
                    <button className="btn sm danger" onClick={() => deleteBl(selectedBl)} disabled={busy}>Delete</button>
                  </div>
                </div>
                {selectedBl.snapshot_url && (
                  <img src={selectedBl.snapshot_url} alt="baseline" className="cam-img" style={{ maxHeight: 180, objectFit: 'contain', marginBottom: 10 }} />
                )}
                <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>Expected Objects (editable)</div>
                {selectedBl.objects.length === 0 ? (
                  <div className="muted" style={{ fontSize: 12 }}>No objects in this baseline yet. Add expected objects below.</div>
                ) : (
                  <table className="statustable">
                    <thead><tr><th>label</th><th>class</th><th>zone</th><th>conf</th><th></th></tr></thead>
                    <tbody>
                      {selectedBl.objects.map(o => (
                        <tr key={o.id}>
                          <td>{o.label}</td>
                          <td>{o.object_class}</td>
                          <td>{o.expected_zone || '—'}</td>
                          <td>{o.confidence}</td>
                          <td><button className="btn sm danger" onClick={() => removeObjFromBaseline(o.id)}>×</button></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                <div className="form-row" style={{ marginTop: 10, marginBottom: 0 }}>
                  <input value={newObjClass} onChange={e => setNewObjClass(e.target.value)} placeholder="class (laptop)" style={{ width: 100 }} />
                  <input value={newObjColor} onChange={e => setNewObjColor(e.target.value)} placeholder="color (black)" style={{ width: 95 }} />
                  <input value={newObjLabel} onChange={e => setNewObjLabel(e.target.value)} placeholder="custom label" style={{ flex: 1 }} />
                  <button className="btn sm sec" onClick={addObjectToBaseline} disabled={busy}>+ Add Object</button>
                </div>
              </div>
            )}
          </div>
        )}

        {blDiff && <DiffSummary diff={blDiff} />}
      </div>

      {/* 2. Reality Replay */}
      <div className="panel">
        <div className="panel-head">
          <h2>2. REALITY REPLAY — Chronological Visual Diff</h2>
        </div>
        <div className="form-row">
          <select value={camId} onChange={e => setCamId(e.target.value)}>
            <option value="">all cameras</option>
            {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
          </select>
          <select value={obsA} onChange={e => setObsA(e.target.value)}>
            <option value="">earliest observation in range</option>
            {observations.map(o => (
              <option key={o.observation_id} value={o.observation_id}>
                {o.camera_id} · {fmtTime(o.ts)} ({o.objects.length} objs)
              </option>
            ))}
          </select>
          <select value={obsB} onChange={e => setObsB(e.target.value)}>
            <option value="">latest observation in range</option>
            {observations.map(o => (
              <option key={o.observation_id} value={o.observation_id}>
                {o.camera_id} · {fmtTime(o.ts)} ({o.objects.length} objs)
              </option>
            ))}
          </select>
          <button className="btn sm" onClick={runReplay} disabled={busy}>Run Reality Replay</button>
        </div>

        {!replayRes ? (
          <div className="muted">
            Select observations or click <strong>Run Reality Replay</strong> to compare scene states and view chronological history.
          </div>
        ) : (
          <>
            {!replayRes.sufficient_evidence && (
              <div className="muted" style={{ marginBottom: 10 }}>{replayRes.reason}</div>
            )}
            {replayRes.sufficient_evidence && <DiffSummary diff={replayRes} />}
            <div className="section-title" style={{ marginTop: 18 }}>Chronological History ({replayRes.timeline?.length || 0})</div>
            {replayRes.timeline?.length === 0 ? (
              <div className="empty">No stored observations or events in this period.</div>
            ) : (
              <div className="timeline">
                {replayRes.timeline.map((item, idx) => (
                  <div key={item.id + idx} className="tl-row">
                    <div className="tl-time">{fmtTime(item.ts)}</div>
                    <div className="tl-type">
                      <span className="badge type">{item.kind}{item.event_type ? `: ${item.event_type}` : ''}</span>
                    </div>
                    <div className="tl-desc">{item.summary}</div>
                    {item.snapshot_url && <img className="tl-thumb" src={item.snapshot_url} alt="" />}
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
