import { useEffect, useState } from 'react'
import { api, fmtTime } from '../api'

const NODE_COLORS = {
  CAMERA: '#5aa2ff',
  ZONE: '#50f08c',
  OBJECT: '#ffb454',
  BASELINE: '#cf8df0',
  OBSERVATION: '#5ec6e3',
  EVENT: '#ff8e9e',
}

function GraphCanvas({ graph }) {
  const nodes = (graph?.nodes || []).slice(0, 48)
  const edges = graph?.edges || []
  if (nodes.length === 0) {
    return <div className="empty">No memory graph nodes yet. Ingest events/observations or click Rebuild Graph.</div>
  }

  // Group nodes into clean horizontal columns by type for readable deterministic layout
  const groups = ['CAMERA', 'ZONE', 'OBJECT', 'BASELINE', 'OBSERVATION', 'EVENT']
  const byType = {}
  groups.forEach(g => { byType[g] = [] })
  nodes.forEach(n => { (byType[n.node_type] = byType[n.node_type] || []).push(n) })

  const activeGroups = groups.filter(g => (byType[g] || []).length > 0)
  const W = 920
  const maxRows = Math.max(...activeGroups.map(g => byType[g].length), 1)
  const H = Math.max(320, maxRows * 58 + 70)
  const pos = {}

  activeGroups.forEach((g, colIdx) => {
    const x = 90 + colIdx * ((W - 180) / Math.max(1, activeGroups.length - 1))
    const col = byType[g]
    col.forEach((n, rowIdx) => {
      const y = 55 + rowIdx * ((H - 90) / Math.max(1, col.length))
      pos[n.node_id] = { x, y }
    })
  })

  return (
    <svg className="graph-canvas" viewBox={`0 0 ${W} ${H}`}>
      <defs>
        <marker id="arrow" markerWidth="8" markerHeight="6" refX="18" refY="3" orient="auto">
          <polygon points="0 0, 8 3, 0 6" fill="#4b5675" />
        </marker>
      </defs>
      {edges.map((e, i) => {
        const a = pos[e.src], b = pos[e.dst]
        if (!a || !b) return null
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2
        return (
          <g key={e.edge_id || i}>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y}
                  stroke="#36415c" strokeWidth="1.3" markerEnd="url(#arrow)" />
            <text x={mx} y={my - 4} fill="#8a93a8" fontSize="9" textAnchor="middle">
              {e.relation}
            </text>
          </g>
        )
      })}
      {nodes.map(n => {
        const p = pos[n.node_id]
        if (!p) return null
        const fill = NODE_COLORS[n.node_type] || '#8a93a8'
        return (
          <g key={n.node_id}>
            <circle cx={p.x} cy={p.y} r="14" fill="#131722" stroke={fill} strokeWidth="2.5" />
            <text x={p.x} y={p.y + 3} fill={fill} fontSize="8" fontWeight="700" textAnchor="middle">
              {n.node_type.slice(0, 3)}
            </text>
            <text x={p.x} y={p.y + 26} fill="#e6e9f0" fontSize="10" textAnchor="middle">
              {String(n.label).slice(0, 22)}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

export default function ProtectionGraphPage() {
  const [cameras, setCameras] = useState([])
  const [objects, setObjects] = useState([])
  const [alerts, setAlerts] = useState([])
  const [zones, setZones] = useState([])
  const [graph, setGraph] = useState(null)

  const [zoneCam, setZoneCam] = useState('')
  const [zoneName, setZoneName] = useState('desk')
  const [relFilter, setRelFilter] = useState('')
  const [objFilter, setObjFilter] = useState('')
  const [loading, setLoading] = useState(true)
  const [err, setErr] = useState(null)

  const loadAll = async () => {
    try {
      const gParams = {}
      if (relFilter) gParams.relation = relFilter
      if (objFilter) gParams.object_id = objFilter
      const [c, o, a, z, g] = await Promise.all([
        api.cameras(),
        api.protectedObjects(),
        api.alerts(),
        api.zones(),
        api.memoryGraph(gParams),
      ])
      setCameras(c)
      if (!zoneCam && c.length > 0) setZoneCam(c[0].camera_id)
      setObjects(o.objects || [])
      setAlerts(a.alerts || [])
      setZones(z.zones || [])
      setGraph(g)
      setErr(null)
    } catch (e) {
      setErr(`Failed to load protection/graph data: ${e.message}`)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadAll() }, [relFilter, objFilter])

  const createZone = async () => {
    if (!zoneCam || !zoneName.trim()) return
    try {
      await api.createZone({ camera_id: zoneCam, name: zoneName.trim() })
      await loadAll()
    } catch (e) { setErr(e.message) }
  }

  const updateProtection = async (obj, patch) => {
    try {
      await api.patchProtectedObject(obj.object_id, patch)
      await loadAll()
    } catch (e) { setErr(e.message) }
  }

  const ack = async (alertId, status) => {
    try {
      await api.ackAlert(alertId, status)
      await loadAll()
    } catch (e) { setErr(e.message) }
  }

  const rebuild = async () => {
    try {
      await api.rebuildGraph()
      await loadAll()
    } catch (e) { setErr(e.message) }
  }

  if (loading) return <div className="empty">Loading Object Protection &amp; Memory Graph…</div>

  return (
    <div>
      <div className="hero" style={{ marginBottom: 16 }}>
        <h1>Intelligent Protection &amp; <em>Memory Graph</em></h1>
        <p>Configure monitoring modes (PROTECTED, TRACK_ONLY, IGNORE), expected zones, multi-frame confirmation, and inspect the physical world graph.</p>
      </div>

      {err && <div className="error-banner">{err}</div>}

      {/* 1. Zones & Object Protection */}
      <div className="panel">
        <div className="panel-head">
          <h2>1. INTELLIGENT OBJECT PROTECTION</h2>
        </div>

        <div className="form-row">
          <select value={zoneCam} onChange={e => setZoneCam(e.target.value)}>
            <option value="">select camera…</option>
            {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
          </select>
          <input value={zoneName} onChange={e => setZoneName(e.target.value)} placeholder="Zone name (e.g. desk)" />
          <button className="btn sm sec" onClick={createZone} disabled={!zoneCam}>+ Add Zone</button>
          <span className="muted" style={{ fontSize: 12 }}>
            Configured zones: {zones.length ? zones.map(z => `${z.name} (${z.camera_id})`).join(', ') : 'none'}
          </span>
        </div>

        {objects.length === 0 ? (
          <div className="muted">No persistent objects registered yet. Learn a baseline or ingest observations to populate objects.</div>
        ) : (
          <table className="statustable">
            <thead>
              <tr>
                <th>object</th><th>status</th><th>mode</th><th>expected zone</th>
                <th>confirm (s / frames)</th><th>conf gate</th><th>last seen</th>
              </tr>
            </thead>
            <tbody>
              {objects.map(o => (
                <tr key={o.object_id}>
                  <td>
                    <strong>{o.canonical_name}</strong>
                    <div className="muted" style={{ fontSize: 11, fontFamily: 'var(--mono)' }}>{o.object_id}</div>
                  </td>
                  <td><span className="badge">{o.status}</span></td>
                  <td>
                    <select value={o.monitoring_mode}
                            onChange={e => updateProtection(o, { monitoring_mode: e.target.value })}>
                      <option value="PROTECTED">PROTECTED</option>
                      <option value="TRACK_ONLY">TRACK_ONLY</option>
                      <option value="IGNORE">IGNORE</option>
                    </select>
                  </td>
                  <td>
                    <input defaultValue={o.expected_zone || ''}
                           style={{ width: 100 }}
                           onBlur={e => {
                             if (e.target.value !== (o.expected_zone || ''))
                               updateProtection(o, { expected_zone: e.target.value || null })
                           }}
                           placeholder="zone" />
                  </td>
                  <td style={{ fontFamily: 'var(--mono)', fontSize: 12 }}>
                    {o.missing_confirm_s}s / {o.min_frames_confirm}f
                  </td>
                  <td style={{ fontFamily: 'var(--mono)', fontSize: 12 }}>{o.conf_threshold}</td>
                  <td>{fmtTime(o.last_seen_ts)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        <div className="section-title" style={{ marginTop: 18 }}>
          Protection Alerts ({alerts.length})
        </div>
        {alerts.length === 0 ? (
          <div className="muted">No protection alerts recorded.</div>
        ) : (
          alerts.map(a => (
            <div key={a.alert_id} className={'alert-card' + (a.status !== 'CONFIRMED' ? ' ack' : '')}>
              <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
                {a.evidence_snapshot_url && (
                  <img src={a.evidence_snapshot_url} alt="" className="tl-thumb" />
                )}
                <div>
                  <div>
                    <span className="pill moved">{a.alert_type}</span>{' '}
                    <span className="badge">{a.status}</span>{' '}
                    <span className="muted" style={{ fontSize: 12 }}>{fmtTime(a.ts)} · {a.frames_confirmed} frame(s)</span>
                  </div>
                  <div style={{ marginTop: 4 }}>{a.message}</div>
                </div>
              </div>
              {a.status === 'CONFIRMED' && (
                <div style={{ display: 'flex', gap: 6 }}>
                  <button className="btn sm sec" onClick={() => ack(a.alert_id, 'ACKNOWLEDGED')}>Acknowledge</button>
                  <button className="btn sm" onClick={() => ack(a.alert_id, 'RESOLVED')}>Resolve</button>
                </div>
              )}
            </div>
          ))
        )}
      </div>

      {/* 2. Physical World Memory Graph */}
      <div className="panel">
        <div className="panel-head">
          <h2>2. PHYSICAL WORLD MEMORY GRAPH</h2>
          <select value={relFilter} onChange={e => setRelFilter(e.target.value)}>
            <option value="">all relations</option>
            {['OBSERVED_IN', 'ASSOCIATED_WITH', 'MOVED_TO', 'BEFORE', 'AFTER'].map(r => (
              <option key={r} value={r}>{r}</option>
            ))}
          </select>
          <select value={objFilter} onChange={e => setObjFilter(e.target.value)}>
            <option value="">all objects</option>
            {objects.map(o => <option key={o.object_id} value={o.object_id}>{o.canonical_name}</option>)}
          </select>
          <button className="btn sm sec" onClick={rebuild}>Rebuild Graph</button>
        </div>

        <GraphCanvas graph={graph} />

        {graph?.stats && (
          <div className="muted" style={{ fontSize: 12, marginTop: 8 }}>
            Nodes: {graph.stats.nodes} · Edges: {graph.stats.edges} ·
            Types: {Object.entries(graph.stats.node_types || {}).map(([k, v]) => `${k}:${v}`).join(' ')}
          </div>
        )}
      </div>
    </div>
  )
}
