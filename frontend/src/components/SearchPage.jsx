import { useRef, useState } from 'react'
import { api, fmtTime } from '../api'

const EXAMPLES = [
  'Where was my laptop last seen?',
  'When did Person #1 enter?',
  'Where did Person #1 move?',
  'How long was Person #1 visible?',
  'How many people appeared?',
  'What changed on the desk?',
]

const PROVENANCE_HINT = {
  'OBSERVED': 'Directly retrieved from stored camera events.',
  'PREDICTED': 'Extrapolated from an observed trend — not an observation.',
  'SIMULATED': 'Hypothetical scenario arithmetic — not an observation.',
  'POSSIBLE MATCH': 'Fuzzy match against remembered sightings — verify with the evidence frame.',
  'MODEL-DERIVED EVENT': 'Observed visual evidence classified by the trained ECHO Event Model — a model inference, not a direct observation.',
}

export default function SearchPage() {
  const [q, setQ] = useState('')
  const [res, setRes] = useState(null)
  const [sel, setSel] = useState(0)
  const [busy, setBusy] = useState(false)
  const [listening, setListening] = useState(false)
  const [appearanceFile, setAppearanceFile] = useState(null)
  const [appearanceBusy, setAppearanceBusy] = useState(false)
  const [appearanceResult, setAppearanceResult] = useState(null)
  const [appearanceError, setAppearanceError] = useState(null)
  const recRef = useRef(null)

  const runAppearanceSearch = async () => {
    if (!appearanceFile) return
    setAppearanceBusy(true)
    setAppearanceError(null)
    try {
      setAppearanceResult(await api.appearanceSearchUpload(appearanceFile, { limit: 20, offset: 0 }))
    } catch (error) {
      setAppearanceResult(null)
      setAppearanceError(error.message)
    } finally {
      setAppearanceBusy(false)
    }
  }

  const run = async (query) => {
    const text = query ?? q
    if (!text.trim()) return
    setQ(text); setBusy(true)
    try { setRes(await api.search(text)); setSel(0) }
    catch { setRes({ answer: 'Backend unreachable.', results: [] }) }
    setBusy(false)
  }

  // Voice search: browser speech-to-text only — the transcript feeds the SAME
  // /api/search pipeline as typed queries. No camera footage leaves the system.
  const SR = typeof window !== 'undefined' &&
    (window.SpeechRecognition || window.webkitSpeechRecognition)
  const toggleMic = () => {
    if (!SR) return
    if (listening) { recRef.current?.stop(); return }
    const rec = new SR()
    recRef.current = rec
    rec.lang = 'en-IN'
    rec.interimResults = true
    rec.onresult = (e) => {
      const text = Array.from(e.results).map(r => r[0].transcript).join(' ').trim()
      setQ(text)
      if (e.results[e.results.length - 1].isFinal) run(text)
    }
    rec.onend = () => setListening(false)
    rec.onerror = () => setListening(false)
    setListening(true)
    rec.start()
  }

  const top = res?.results?.[sel]
  const frame = top?.evidence?.find(e => e.kind === 'frame') || top?.evidence?.[0]
  const lastFrame = top?.evidence?.find(e => e.kind === 'frame_last')
  const clip = top?.evidence?.find(e => e.kind === 'clip')
  const [showClip, setShowClip] = useState(false)

  return (
    <div>
      <div className="hero">
        <h1>Ask the room what it <em>remembers</em></h1>
        <p>Natural-language search over everything the cameras have observed — every answer backed by visual evidence.</p>
      </div>

      <div className="searchrow">
        <input value={q} onChange={e => setQ(e.target.value)}
               onKeyDown={e => e.key === 'Enter' && run()}
               placeholder='e.g. "Where was the projector last seen?" — or use the mic' />
        <button className={'btn mic' + (listening ? ' listening' : '')}
                onClick={toggleMic}
                disabled={!SR}
                title={SR ? 'Voice search (browser speech-to-text; the transcript goes through the same search engine)'
                          : 'Voice input not supported by this browser — typed search works identically'}>
          {listening ? '● listening…' : '🎤'}
        </button>
        <button className="btn" onClick={() => run()} disabled={busy}>
          {busy ? '…' : 'Search'}
        </button>
      </div>
      <div className="chips">
        {EXAMPLES.map(ex => <span key={ex} className="chip" onClick={() => run(ex)}>{ex}</span>)}
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h3>Search by person appearance</h3>
        <p className="muted" style={{ fontSize: 12 }}>
          Upload a photo to find visually similar clothing/appearance observations. Results are candidates only;
          no identity, face, or person-reidentification claim is made.
        </p>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <input
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(event) => setAppearanceFile(event.target.files?.[0] || null)}
          />
          <button
            className="btn"
            type="button"
            onClick={runAppearanceSearch}
            disabled={!appearanceFile || appearanceBusy}
          >
            {appearanceBusy ? 'Searching…' : 'Search appearance'}
          </button>
        </div>
        {appearanceError && <div className="empty" style={{ marginTop: 10 }}>{appearanceError}</div>}
        {appearanceResult && (
          <div style={{ marginTop: 12 }}>
            <div className="muted" style={{ fontSize: 12, marginBottom: 8 }}>
              {appearanceResult.total} visual candidate(s). The uploaded reference is not retained.
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))', gap: 10 }}>
              {appearanceResult.candidates.map((candidate) => (
                <div key={candidate.observation_id} className="tl-row" style={{ display: 'block' }}>
                  <div style={{ position: 'relative', overflow: 'hidden', borderRadius: 6 }}>
                    <img
                      src={candidate.snapshot_url}
                      alt="Person appearance candidate"
                      style={{ width: '100%', maxHeight: 180, objectFit: 'contain', display: 'block' }}
                    />
                    {candidate.bbox && candidate.bbox.length === 4 && candidate.frame_w && candidate.frame_h && (
                      <div
                        title="Detected person bounding box"
                        style={{
                          position: 'absolute',
                          left: `${100 * candidate.bbox[0] / candidate.frame_w}%`,
                          top: `${100 * candidate.bbox[1] / candidate.frame_h}%`,
                          width: `${100 * candidate.bbox[2] / candidate.frame_w}%`,
                          height: `${100 * candidate.bbox[3] / candidate.frame_h}%`,
                          border: '2px solid var(--accent)',
                          pointerEvents: 'none',
                        }}
                      />
                    )}
                  </div>
                  <div style={{ marginTop: 6 }}>
                    <strong>{candidate.person_label || 'Person'}</strong>
                    {candidate.person_track_id && (
                      <span className="muted"> · {candidate.person_track_id}</span>
                    )}
                  </div>
                  <div className="muted" style={{ fontSize: 12 }}>
                    {candidate.camera_name || candidate.camera_id}
                    {candidate.recording_id && ` · ${candidate.recording_id}`}
                  </div>
                  <div className="muted" style={{ fontSize: 12 }}>
                    {candidate.video_offset_s != null
                      ? `+${Number(candidate.video_offset_s).toFixed(1)}s into recording`
                      : fmtTime(candidate.ts)}
                  </div>
                  <div style={{ marginTop: 6 }}>
                    <span className="badge">Visual similarity {Math.round(candidate.visual_similarity * 100)}%</span>
                  </div>
                  {candidate.frame_url && (
                    <a className="chip" href={candidate.frame_url} style={{ display: 'inline-block', marginTop: 8 }}>
                      Open recording frame
                    </a>
                  )}
                  {candidate.recording_url && (
                    <a className="chip" href={candidate.recording_url} style={{ display: 'inline-block', marginTop: 8, marginLeft: 6 }}>
                      Open video
                    </a>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {res && (
        <>
          <div className="answercard">
            <div className="head">
              {res.provenance && (
                <span className={'prov-badge prov-' + res.provenance.toLowerCase().replace(' ', '-')}
                      title={PROVENANCE_HINT[res.provenance] || ''}>
                  {res.provenance}
                </span>
              )}
              <div className="answer-text">{res.answer}</div>
              {res.latency_ms != null && (
                <div className="latency">
                  answered in {res.latency_ms} ms from {res.memory_size} remembered events
                </div>
              )}
            </div>
            {top && (
              <div className="answer-body">
                <div className="evidence-pane">
                  {showClip && clip
                    ? (clip.mime === 'video/mp4'
                        ? <video src={clip.url} controls autoPlay loop style={{ width: '100%' }} />
                        : <img src={clip.url} alt="evidence clip" />)
                    : frame
                      ? <img src={frame.url} alt="evidence frame" />
                      : <span className="muted">Evidence frame unavailable.</span>}
                  <span className="ev-tag">EVIDENCE · {top.event_id.slice(0, 12)}</span>
                  {clip && (
                    <button className="chip" style={{ position: 'absolute', bottom: 10, right: 10 }}
                            onClick={() => setShowClip(s => !s)}>
                      {showClip ? 'show frame' : '▶ play evidence clip'}
                    </button>
                  )}
                </div>
                <div className="detail-pane">
                  <span className="badge type">{top.event_type}</span>
                  {top.object_class && <span className="badge">{top.object_class}</span>}
                  <dl className="kv">
                    <dt>When</dt><dd>{fmtTime(top.ts)}</dd>
                    <dt>Camera</dt><dd>{top.camera.name} ({top.camera.id})</dd>
                    <dt>Zone</dt><dd>{top.zone || '—'}</dd>
                    <dt>Position</dt><dd>{top.position_hint || '—'}</dd>
                    <dt>Confidence</dt><dd>{top.confidence ?? '—'}</dd>
                    <dt>Match score</dt><dd>{top.score}</dd>
                    {top.match_confidence != null &&
                      <><dt>Match confidence</dt><dd>{Math.round(top.match_confidence * 100)}%</dd></>}
                    {top.attribute_note &&
                      <><dt>Attributes</dt><dd>{top.attribute_note}</dd></>}
                    {top.track_uid &&
                      <><dt>Track</dt><dd>{top.track_uid} <span className="muted">(per-camera ID)</span></dd></>}
                  </dl>
                  {lastFrame && <div style={{ marginTop: 12 }}>
                    <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>last frame before disappearance</div>
                    <img src={lastFrame.url} alt="last frame" style={{ width: '70%', borderRadius: 8 }} />
                  </div>}
                  {res.grounded_on?.length > 0 &&
                    <div className="grounded">grounded_on: {res.grounded_on.join(', ')} — this answer is a retrieved memory, not a generated guess.</div>}
                </div>
              </div>
            )}
          </div>

          {res.comparison && (
            <div className="answercard" style={{ marginTop: 12 }}>
              <div className="head"><div className="answer-text" style={{ fontSize: 14 }}>
                BEFORE / NOW / CHANGE — {res.comparison.camera_name}</div></div>
              <table className="cmp-table">
                <thead><tr><th>object</th><th>before</th><th>now</th><th>change</th></tr></thead>
                <tbody>
                  {res.comparison.changes.map(c => (
                    <tr key={c.object_class}>
                      <td>{c.object_class}</td><td>{c.before}</td><td>{c.now}</td>
                      <td className={c.change > 0 ? 'up' : 'down'}>{c.change > 0 ? '+' : ''}{c.change}</td>
                    </tr>
                  ))}
                  <tr>
                    <td>total events</td><td>{res.comparison.before.total_events}</td>
                    <td>{res.comparison.now.total_events}</td>
                    <td>{res.comparison.now.total_events - res.comparison.before.total_events}</td>
                  </tr>
                  {(res.comparison.before.peak_crowd > 0 || res.comparison.now.peak_crowd > 0) && (
                    <tr>
                      <td>peak crowd</td><td>{res.comparison.before.peak_crowd}</td>
                      <td>{res.comparison.now.peak_crowd}</td><td>{res.comparison.crowd_change}</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          )}

          {(res.baseline_diff || res.replay_diff) && (() => {
            const d = res.baseline_diff || res.replay_diff
            return (
              <div className="answercard" style={{ marginTop: 12, padding: 16 }}>
                <div className="answer-text" style={{ fontSize: 14, marginBottom: 8 }}>
                  SCENE CHANGE EVIDENCE — {d.summary}
                </div>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <span className="pill unchanged">unchanged: {d.counts?.unchanged ?? 0}</span>
                  <span className="pill moved">moved: {d.counts?.moved ?? 0}</span>
                  <span className="pill disappeared">disappeared: {d.counts?.disappeared ?? 0}</span>
                  <span className="pill appeared">appeared: {d.counts?.appeared ?? 0}</span>
                </div>
              </div>
            )
          })()}

          {res.simulation && res.simulation.understood && (
            <div className="answercard" style={{ marginTop: 12 }}>
              <dl className="kv" style={{ padding: '12px 16px' }}>
                {res.simulation.scenario_type === 'physical_object' ? (
                  <>
                    <dt>Object</dt><dd>{res.simulation.object?.canonical_name} ({res.simulation.object?.monitoring_mode})</dd>
                    <dt>Action</dt><dd>{res.simulation.action} (SIMULATED)</dd>
                    <dt>Baseline</dt><dd>{res.simulation.baseline?.name || 'none'}</dd>
                  </>
                ) : (
                  <>
                    <dt>Current (observed)</dt><dd>{res.simulation.current} — {res.simulation.current_basis}</dd>
                    <dt>Scenario</dt><dd>{res.simulation.scenario}</dd>
                    <dt>Estimated result</dt><dd>{res.simulation.estimated} people (SIMULATED)</dd>
                  </>
                )}
              </dl>
            </div>
          )}

          {res.results?.length > 1 && (
            <div className="results">
              {res.results.map((r, i) => {
                const th = r.evidence?.find(e => e.kind === 'frame') || r.evidence?.[0]
                return (
                  <div key={r.event_id} className={'result-row' + (i === sel ? ' selected' : '')}
                       onClick={() => { setSel(i); setShowClip(false) }}>
                    {th ? <img className="result-thumb" src={th.url} alt="" />
                        : <div className="result-thumb" />}
                    <div className="result-main">
                      <div className="result-desc">{r.description}</div>
                      <div className="result-meta">
                        {r.event_type} · {r.camera.name} · {fmtTime(r.ts)}
                      </div>
                    </div>
                    <div className="score">{r.score}</div>
                  </div>
                )
              })}
            </div>
          )}

          {res.parsed && (
            <details className="debug">
              <summary>how ECHO understood this query (parsed filters + fusion debug)</summary>
              <pre>{JSON.stringify({ parsed: res.parsed, top_match_debug: top?.match_debug }, null, 2)}</pre>
            </details>
          )}
        </>
      )}
    </div>
  )
}
