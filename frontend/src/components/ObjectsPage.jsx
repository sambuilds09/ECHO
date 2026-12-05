import { useEffect, useState } from 'react'
import { api, fmtTime } from '../api'

export default function ObjectsPage() {
  const [classes, setClasses] = useState([])
  const [sel, setSel] = useState(null)
  const [hist, setHist] = useState(null)
  const [nowVisible, setNowVisible] = useState({})

  useEffect(() => { api.objects().then(cs => { setClasses(cs); if (cs[0]) setSel(cs[0].object_class) }) }, [])
  useEffect(() => { if (sel) api.objectHistory(sel).then(setHist) }, [sel])
  useEffect(() => {
    const load = () => api.cameras().then(cams => {
      const agg = {}
      cams.forEach(c => {
        const counts = c.live?.meta?.object_counts || {}
        if (c.live?.live) Object.entries(counts).forEach(([k, v]) => { agg[k] = (agg[k] || 0) + v })
      })
      setNowVisible(agg)
    }).catch(() => {})
    load()
    const t = setInterval(load, 4000)
    return () => clearInterval(t)
  }, [])

  return (
    <div>
      {Object.keys(nowVisible).length > 0 && (
        <>
          <div className="section-title">Currently visible <span className="muted">(live tracks right now)</span></div>
          <div className="now-visible">
            {Object.entries(nowVisible).map(([k, v]) => (
              <div key={k} className="stat"><div className="num">{v}</div><div className="lbl">{k}</div></div>
            ))}
          </div>
        </>
      )}
      <div className="section-title">Object history — the story of each object class</div>
      <div className="filterbar">
        {classes.map(c => (
          <button key={c.object_class}
                  className={'tab' + (sel === c.object_class ? ' active' : '')}
                  onClick={() => setSel(c.object_class)}>
            {c.object_class} ({c.event_count})
          </button>
        ))}
      </div>
      {hist && (
        <div className="objhist">
          {hist.events.map(ev => {
            const th = ev.evidence?.find(e => e.kind === 'frame') || ev.evidence?.[0]
            return (
              <div key={ev.event_id} className="node">
                <div style={{ display: 'flex', gap: 14, alignItems: 'center' }}>
                  {th && <img className="tl-thumb" src={th.url} alt="" style={{ width: 110, height: 62 }} />}
                  <div>
                    <div><span className="badge type">{ev.event_type}</span>
                      <span className="muted" style={{ fontFamily: 'var(--mono)', fontSize: 12 }}> {fmtTime(ev.ts)}</span></div>
                    <div style={{ marginTop: 6, fontSize: 13 }}>{ev.description}</div>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
