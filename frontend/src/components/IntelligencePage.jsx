import { useEffect, useState } from 'react'
import { api, fmtTime } from '../api'

/* Intelligence tab: PREDICT / COMPARE / WHAT-IF.
   Every panel is a thin view over the analytics API — all numbers come from
   stored events, and non-observed items carry PREDICTED / SIMULATED badges. */

const Prov = ({ p }) => (
  <span className={'prov-badge prov-' + p.toLowerCase().replace(' ', '-')}>{p}</span>
)

function TrendsPanel({ cameras }) {
  const [cam, setCam] = useState('')
  const [data, setData] = useState(null)
  const [err, setErr] = useState(null)

  useEffect(() => {
    const params = { window_hours: 24 }
    if (cam) params.camera_id = cam
    api.trends(params).then(d => { setData(d); setErr(null) })
      .catch(() => setErr('Trend analysis unavailable (backend offline?)'))
  }, [cam])

  return (
    <div className="panel">
      <div className="panel-head">
        <h2>PREDICT — activity trends (last 24 h)</h2>
        <select value={cam} onChange={e => setCam(e.target.value)}>
          <option value="">all cameras</option>
          {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
        </select>
      </div>
      {err && <div className="muted">{err}</div>}
      {data && data.findings.length === 0 &&
        <div className="muted">Not enough stored events in this window to compute a trend.</div>}
      {data && data.findings.map((f, i) => (
        <div key={i} className="finding">
          <Prov p={f.provenance} />
          <span>{f.statement}</span>
        </div>
      ))}
      {data && <div className="muted" style={{ fontSize: 12, marginTop: 8 }}>{data.note}</div>}
    </div>
  )
}

function ComparePanel({ cameras }) {
  const [cam, setCam] = useState('')
  const [hours, setHours] = useState(2)
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)

  const run = async () => {
    setBusy(true)
    const now = Date.now() / 1000
    try {
      setData(await api.compare({
        camera_id: cam || null,
        period_a: [now - 2 * hours * 3600, now - hours * 3600],
        period_b: [now - hours * 3600, now],
      }))
    } catch { setData(null) }
    setBusy(false)
  }

  return (
    <div className="panel">
      <div className="panel-head">
        <h2>COMPARE — before vs now</h2>
        <select value={cam} onChange={e => setCam(e.target.value)}>
          <option value="">all cameras</option>
          {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
        </select>
        <select value={hours} onChange={e => setHours(Number(e.target.value))}>
          <option value={1}>last hour vs the hour before</option>
          <option value={2}>last 2 h vs the 2 h before</option>
          <option value={12}>last 12 h vs the 12 h before</option>
          <option value={24}>today vs yesterday (24 h windows)</option>
        </select>
        <button className="btn" onClick={run} disabled={busy}>{busy ? '…' : 'Compare'}</button>
      </div>
      {data && (
        <>
          <div className="finding"><Prov p={data.provenance} /><span>{data.summary}</span></div>
          <table className="cmp-table">
            <thead><tr><th></th><th>BEFORE ({fmtTime(data.before.from)} – {fmtTime(data.before.to)})</th>
              <th>NOW ({fmtTime(data.now.from)} – {fmtTime(data.now.to)})</th><th>CHANGE</th></tr></thead>
            <tbody>
              <tr><td>total events</td><td>{data.before.total_events}</td>
                <td>{data.now.total_events}</td>
                <td>{data.now.total_events - data.before.total_events}</td></tr>
              <tr><td>peak crowd</td><td>{data.before.peak_crowd}</td>
                <td>{data.now.peak_crowd}</td><td>{data.crowd_change}</td></tr>
              {data.changes.map(c => (
                <tr key={c.object_class}><td>{c.object_class}</td><td>{c.before}</td>
                  <td>{c.now}</td>
                  <td className={c.change > 0 ? 'up' : 'down'}>{c.change > 0 ? '+' : ''}{c.change}</td></tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  )
}

function WhatIfPanel({ cameras }) {
  const [cam, setCam] = useState('')
  const [q, setQ] = useState('What if I remove the black laptop from the desk?')
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)

  const [objects, setObjects] = useState([])
  const [simAction, setSimAction] = useState('remove')
  const [simObjId, setSimObjId] = useState('')
  const [targetZone, setTargetZone] = useState('')

  useEffect(() => {
    api.protectedObjects().then(r => {
      const objs = r.objects || []
      setObjects(objs)
      if (objs[0]) setSimObjId(objs[0].object_id)
    }).catch(() => {})
  }, [])

  const run = async () => {
    if (!q.trim()) return
    setBusy(true)
    try { setData(await api.whatIf({ query: q, camera_id: cam || null })) }
    catch { setData({ provenance: 'SIMULATED', answer: 'Backend unreachable.' }) }
    setBusy(false)
  }

  const runStructured = async () => {
    setBusy(true)
    try {
      setData(await api.whatIfSimulate({
        action: simAction,
        object_id: simObjId || null,
        camera_id: cam || null,
        target_zone: targetZone || null,
      }))
    } catch (e) {
      setData({ provenance: 'SIMULATED', answer: `Simulation failed: ${e.message}` })
    }
    setBusy(false)
  }

  return (
    <div className="panel">
      <div className="panel-head">
        <h2>WHAT IF — Physical Intelligence &amp; Crowd Simulator</h2>
        <select value={cam} onChange={e => setCam(e.target.value)}>
          <option value="">all cameras</option>
          {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
        </select>
      </div>

      <div className="form-row">
        <select value={simAction} onChange={e => setSimAction(e.target.value)}>
          <option value="remove">Simulate Object Removal</option>
          <option value="move">Simulate Object Movement</option>
          <option value="zone_exit">Simulate Zone Exit</option>
        </select>
        <select value={simObjId} onChange={e => setSimObjId(e.target.value)}>
          <option value="">select stored object…</option>
          {objects.map(o => (
            <option key={o.object_id} value={o.object_id}>
              {o.canonical_name} ({o.monitoring_mode})
            </option>
          ))}
        </select>
        {simAction !== 'remove' && (
          <input value={targetZone} onChange={e => setTargetZone(e.target.value)}
                 placeholder="Target zone (e.g. shelf / outside)" />
        )}
        <button className="btn sm" onClick={runStructured} disabled={busy || !simObjId}>
          Run Physical Simulation
        </button>
      </div>

      <div className="searchrow" style={{ margin: '8px 0' }}>
        <input value={q} onChange={e => setQ(e.target.value)}
               onKeyDown={e => e.key === 'Enter' && run()}
               placeholder='e.g. "What if the black laptop is removed?" or "What if the crowd doubles?"' />
        <button className="btn" onClick={run} disabled={busy}>{busy ? '…' : 'Simulate'}</button>
      </div>
      <div className="chips">
        {['What if I remove the black laptop from the desk?',
          'What if the red backpack is moved to shelf?',
          'What if another 10 people enter?',
          'What if the crowd doubles?'].map(ex =>
          <span key={ex} className="chip" onClick={() => setQ(ex)}>{ex}</span>)}
      </div>
      {data && (
        <div style={{ marginTop: 12 }}>
          <div className="finding">
            <Prov p={data.provenance || 'SIMULATED'} />
            <span>{data.answer}</span>
          </div>
          {data.potential_alerts?.length > 0 && (
            <div style={{ marginTop: 8 }}>
              {data.potential_alerts.map((pa, i) => (
                <div key={i} className="alert-card">
                  <div>
                    <span className="prov-badge prov-simulated">SIMULATED ALERT</span>
                    <span className="pill moved">{pa.alert_type}</span>{' '}
                    <span>{pa.reason}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function IntelligencePage() {
  const [cameras, setCameras] = useState([])
  useEffect(() => { api.cameras().then(setCameras).catch(() => setCameras([])) }, [])
  return (
    <div>
      <div className="hero" style={{ marginBottom: 16 }}>
        <h1>Intelligence over <em>remembered</em> events</h1>
        <p>Trends, comparisons and simulations computed from stored observations only —
           anything that is not a direct observation is labelled PREDICTED or SIMULATED.</p>
      </div>
      <TrendsPanel cameras={cameras} />
      <ComparePanel cameras={cameras} />
      <WhatIfPanel cameras={cameras} />
    </div>
  )
}
