import { useEffect, useState } from 'react'
import { api, fmtTime } from '../api'

const toUnix = (v) => (v ? Math.floor(new Date(v).getTime() / 1000) : null)

export default function TimelinePage() {
  const [data, setData] = useState(null)
  const [cams, setCams] = useState([])
  const [objects, setObjects] = useState([])
  const [type, setType] = useState('')
  const [camera, setCamera] = useState('')
  const [object, setObject] = useState('')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [error, setError] = useState(false)

  useEffect(() => {
    api.cameras().then(setCams).catch(() => {})
    api.objects().then(setObjects).catch(() => {})
  }, [])

  useEffect(() => {
    const params = {}
    if (type) params.type = type
    if (camera) params.camera = camera
    if (object) params.object = object
    if (toUnix(from)) params.from = toUnix(from)
    if (toUnix(to)) params.to = toUnix(to)
    const load = () => api.events(params)
      .then(d => { setData(d); setError(false) })
      .catch(() => setError(true))
    load()
    const t = setInterval(load, 8000)
    return () => clearInterval(t)
  }, [type, camera, object, from, to])

  return (
    <div>
      <div className="section-title">Event timeline {data && <span className="muted">({data.total} events)</span>}</div>
      <div className="filterbar">
        <select value={type} onChange={e => setType(e.target.value)}>
          <option value="">all event types</option>
          {['object_appeared', 'object_last_seen', 'crowd_formed', 'crowd_dispersed'].map(t =>
            <option key={t} value={t}>{t}</option>)}
        </select>
        <select value={camera} onChange={e => setCamera(e.target.value)}>
          <option value="">all cameras</option>
          {cams.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
        </select>
        <select value={object} onChange={e => setObject(e.target.value)}>
          <option value="">all objects</option>
          {objects.map(o => <option key={o.object_class} value={o.object_class}>{o.object_class}</option>)}
        </select>
        <input type="datetime-local" value={from} onChange={e => setFrom(e.target.value)} title="from" />
        <input type="datetime-local" value={to} onChange={e => setTo(e.target.value)} title="to" />
        {(type || camera || object || from || to) && (
          <button className="chip" onClick={() => { setType(''); setCamera(''); setObject(''); setFrom(''); setTo('') }}>
            clear filters
          </button>
        )}
      </div>
      {error && <div className="empty">Could not load events — backend unreachable. Retrying…</div>}
      <div className="timeline">
        {data?.events?.map(ev => {
          const th = ev.evidence?.find(e => e.kind === 'frame') || ev.evidence?.[0]
          return (
            <div key={ev.event_id} className="tl-row">
              <div className="tl-time">{fmtTime(ev.ts)}</div>
              <div className="tl-type">
                <span className="badge type">{ev.event_type}</span>
              </div>
              <div className="tl-desc">{ev.description}</div>
              {th && <img className="tl-thumb" src={th.url} alt="" />}
            </div>
          )
        })}
        {data && data.events.length === 0 && <div className="empty">no events match these filters</div>}
      </div>
    </div>
  )
}
