import { useEffect, useState } from 'react'
import { api, fmtTime, getEchoKey, setEchoKey } from '../api'

function originBadgeClass(cat) {
  if (cat === 'test_or_simulated') return 'pill origin-test'
  if (cat === 'real_camera') return 'pill origin-real'
  return 'pill origin-unknown'
}

export default function MediaManagerPage({ onDataChanged }) {
  const [data, setData] = useState(null)
  const [cameras, setCameras] = useState([])
  const [objects, setObjects] = useState([])

  const [q, setQ] = useState('')
  const [kind, setKind] = useState('all')
  const [origin, setOrigin] = useState('all')
  const [camFilter, setCamFilter] = useState('')
  const [objFilter, setObjFilter] = useState('')
  const [apiKey, setApiKey] = useState(getEchoKey())

  const [selDetections, setSelDetections] = useState({})
  const [selImages, setSelImages] = useState({})
  const [previewItem, setPreviewItem] = useState(null)
  const [confirmModal, setConfirmModal] = useState(null)

  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [notice, setNotice] = useState(null)

  const loadAll = async () => {
    try {
      const [g, cams, objs] = await Promise.all([
        api.mediaGallery({
          q, kind, origin,
          camera_id: camFilter,
          object_class: objFilter,
          limit: 200,
        }),
        api.cameras(),
        api.objects(),
      ])
      setData(g)
      setCameras(cams)
      setObjects(objs)
      setErr(null)
    } catch (e) {
      setErr(`Failed to load gallery: ${e.message}`)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadAll() }, [kind, origin, camFilter, objFilter])

  const detections = data?.detections || []
  const images = data?.images || []
  const summary = data?.summary || {}

  const selectedDetList = detections.filter(d => selDetections[d.uid])
  const selectedImgList = images.filter(im => selImages[im.media_id])

  const toggleDet = (uid) => setSelDetections(s => ({ ...s, [uid]: !s[uid] }))
  const toggleImg = (mid) => setSelImages(s => ({ ...s, [mid]: !s[mid] }))

  const selectAllVisibleDetections = () => {
    const allSelected = detections.length > 0 && detections.every(d => selDetections[d.uid])
    if (allSelected) setSelDetections({})
    else setSelDetections(Object.fromEntries(detections.map(d => [d.uid, true])))
  }

  const selectAllVisibleImages = () => {
    const allSelected = images.length > 0 && images.every(im => selImages[im.media_id])
    if (allSelected) setSelImages({})
    else setSelImages(Object.fromEntries(images.map(im => [im.media_id, true])))
  }

  const runAction = async (fn, successMsgFn) => {
    setBusy(true); setErr(null); setNotice(null)
    try {
      const res = await fn()
      setConfirmModal(null)
      setSelDetections({})
      setSelImages({})
      setNotice(successMsgFn(res))
      await loadAll()
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setConfirmModal(null)
      setErr(e.message === '401' || String(e.message).includes('invalid API key')
        ? 'Authentication failed (401): enter a valid X-Echo-Key in the toolbar.'
        : `Operation failed: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  const askDeleteSingleDetection = (det) => {
    setConfirmModal({
      title: 'Permanently Delete Detection?',
      body: `This will permanently delete ${det.kind} "${det.detection_id}" (${det.object_name} @ ${det.camera_name}) and clean up its graph/replay/vector links. Unshared media files will also be removed; shared files will be preserved.`,
      dangerLabel: 'Delete Detection',
      onConfirm: () => runAction(
        () => api.deleteDetection(det.kind, det.detection_id, true),
        (res) => `Deleted ${res.kind} ${res.detection_id}. Files removed: ${res.deleted_files.length}; shared files preserved: ${res.preserved_shared_files.length}.`,
      ),
    })
  }

  const askBulkDeleteDetections = () => {
    if (selectedDetList.length === 0) return
    setConfirmModal({
      title: `Permanently Delete ${selectedDetList.length} Selected Detection(s)?`,
      body: `Selected events/observations and their graph, replay, and vector links will be permanently removed. Camera configurations, zones, and shared media files remain preserved.`,
      dangerLabel: `Delete ${selectedDetList.length} Detection(s)`,
      onConfirm: () => runAction(
        () => api.bulkDeleteDetections(selectedDetList.map(d => ({ kind: d.kind, detection_id: d.detection_id })), true),
        (res) => `Bulk deleted ${res.deleted_count} detection(s). Files removed: ${res.deleted_files.length}; shared preserved: ${res.preserved_shared_files.length}.`,
      ),
    })
  }

  const askDeleteSelectedImages = () => {
    if (selectedImgList.length === 0) return
    const sharedCount = selectedImgList.filter(im => im.is_shared).length
    setConfirmModal({
      title: `Permanently Delete ${selectedImgList.length} Selected Image(s)?`,
      body: `Physical files will only be deleted if they are not shared by other records.` +
            (sharedCount ? ` Note: ${sharedCount} selected image(s) are currently shared and will remain preserved if still referenced.` : ''),
      dangerLabel: `Delete ${selectedImgList.length} Image(s)`,
      onConfirm: () => runAction(
        () => api.deleteImages(selectedImgList.map(im => im.media_id)),
        (res) => `Removed ${res.deleted_files.length} unshared file(s). Detached records: ${res.detached_records.length}. Shared files preserved: ${res.preserved_shared.length}.`,
      ),
    })
  }

  const askClearTestingDetections = () => {
    setConfirmModal({
      title: 'Clear All Testing / Simulated Detections?',
      body: `This permanently deletes detections explicitly tagged as test, synthetic, or demo/simulated in stored metadata${camFilter ? ` for camera ${camFilter}` : ''}. Real camera captures and unclassified records are NOT deleted.`,
      dangerLabel: 'Clear Testing Detections',
      onConfirm: () => runAction(
        () => api.clearTestingDetections(camFilter || null, true),
        (res) => `Cleared ${res.deleted_count} testing detection(s). Files removed: ${res.deleted_files.length}; shared preserved: ${res.preserved_shared_files.length}.`,
      ),
    })
  }

  const askClearTestMedia = () => {
    setConfirmModal({
      title: 'Clear Test-Generated Media?',
      body: `This permanently removes image files explicitly associated with test/simulated metadata that are not shared by real camera captures, unclassified records, or baselines.`,
      dangerLabel: 'Clear Test-Generated Media',
      onConfirm: () => runAction(
        () => api.clearTestMedia(camFilter || null),
        (res) => `Cleared ${res.deleted_files.length} test media file(s). Preserved shared/baseline files: ${res.preserved_shared.length}.`,
      ),
    })
  }

  return (
    <div>
      <div className="hero" style={{ marginBottom: 16 }}>
        <h1>Detection &amp; <em>Media Manager</em></h1>
        <p>Inspect, preview, filter, and safely delete test/simulated assets and camera snapshots while preserving cameras, zones, credentials, and shared evidence.</p>
      </div>

      {err && <div className="error-banner">{err}</div>}
      {notice && <div className="ok-banner">{notice}</div>}

      {/* Summary stats */}
      <div className="statgrid">
        <div className="stat"><div className="num">{summary.total_detections ?? 0}</div><div className="lbl">detections shown</div></div>
        <div className="stat"><div className="num">{summary.test_detections ?? 0}</div><div className="lbl">testing / simulated detections</div></div>
        <div className="stat"><div className="num">{summary.total_images ?? 0}</div><div className="lbl">media images shown</div></div>
        <div className="stat"><div className="num">{summary.shared_images ?? 0}</div><div className="lbl">shared images protected</div></div>
      </div>

      {/* Search, filters & auth key */}
      <div className="panel">
        <div className="form-row">
          <input value={q} onChange={e => setQ(e.target.value)}
                 onKeyDown={e => e.key === 'Enter' && loadAll()}
                 placeholder="Search detection ID, object, camera, source, or file path…"
                 style={{ flex: 1, minWidth: 220 }} />
          <select value={kind} onChange={e => setKind(e.target.value)}>
            <option value="all">All types (Detections + Images)</option>
            <option value="event">Events only</option>
            <option value="observation">Observations only</option>
            <option value="image">Images only</option>
          </select>
          <select value={origin} onChange={e => setOrigin(e.target.value)}>
            <option value="all">All sources</option>
            <option value="test_or_simulated">Test / AI / Simulated</option>
            <option value="real_camera">Real Camera Captures</option>
            <option value="unknown">Unclassified</option>
          </select>
          <select value={camFilter} onChange={e => setCamFilter(e.target.value)}>
            <option value="">All cameras</option>
            {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
          </select>
          <select value={objFilter} onChange={e => setObjFilter(e.target.value)}>
            <option value="">All objects</option>
            {objects.map(o => <option key={o.object_class} value={o.object_class}>{o.object_class}</option>)}
          </select>
          <button className="btn sm" onClick={loadAll} disabled={busy}>Search</button>
        </div>

        <div className="form-row" style={{ marginBottom: 0, justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button className="btn sm danger" onClick={askBulkDeleteDetections}
                    disabled={busy || selectedDetList.length === 0}>
              Delete Selected Detections ({selectedDetList.length})
            </button>
            <button className="btn sm danger" onClick={askDeleteSelectedImages}
                    disabled={busy || selectedImgList.length === 0}>
              Delete Selected Images ({selectedImgList.length})
            </button>
            <button className="btn sm sec" onClick={askClearTestingDetections} disabled={busy}>
              Clear Testing Detections
            </button>
            <button className="btn sm sec" onClick={askClearTestMedia} disabled={busy}>
              Clear Test-Generated Media
            </button>
          </div>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
            <span className="muted" style={{ fontSize: 12 }}>API Key:</span>
            <input type="password" value={apiKey}
                   onChange={e => { setApiKey(e.target.value); setEchoKey(e.target.value) }}
                   style={{ width: 120 }}
                   title="X-Echo-Key used for authenticated delete operations" />
          </div>
        </div>
      </div>

      {loading ? (
        <div className="empty">Loading detections &amp; media gallery…</div>
      ) : (
        <>
          {/* Detections Gallery */}
          {kind !== 'image' && (
            <div className="panel">
              <div className="panel-head">
                <h2>DETECTIONS ({detections.length})</h2>
                {detections.length > 0 && (
                  <button className="btn sm sec" onClick={selectAllVisibleDetections}>
                    {detections.every(d => selDetections[d.uid]) ? 'Unselect All' : 'Select All Visible'}
                  </button>
                )}
              </div>
              {detections.length === 0 ? (
                <div className="empty">No detections match your current filters.</div>
              ) : (
                <div className="gallery-grid">
                  {detections.map(det => (
                    <div key={det.uid} className={'media-card' + (selDetections[det.uid] ? ' selected' : '')}>
                      <div className="media-thumb-wrap" onClick={() => setPreviewItem({ ...det, url: det.preview_url })}>
                        <input type="checkbox" className="media-check"
                               checked={!!selDetections[det.uid]}
                               onClick={e => e.stopPropagation()}
                               onChange={() => toggleDet(det.uid)} />
                        {det.preview_url
                          ? <img src={det.preview_url} alt={det.object_name} />
                          : <span className="muted">No image preview</span>}
                      </div>
                      <div className="media-body">
                        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                          <span className="badge type">{det.kind}</span>
                          <span className={originBadgeClass(det.origin_category)}>{det.origin_label}</span>
                        </div>
                        <strong>{det.object_name}</strong>
                        <div className="media-meta">
                          ID: {det.detection_id}<br />
                          Camera: {det.camera_name} ({det.camera_id}){det.zone ? ` · ${det.zone}` : ''}<br />
                          When: {fmtTime(det.ts)}<br />
                          Source: {det.source}{det.confidence != null ? ` · conf ${det.confidence}` : ''}
                        </div>
                        <div style={{ display: 'flex', gap: 8, marginTop: 'auto', paddingTop: 6 }}>
                          <button className="btn sm sec" onClick={() => setPreviewItem({ ...det, url: det.preview_url })}>
                            Preview
                          </button>
                          <button className="btn sm danger" onClick={() => askDeleteSingleDetection(det)} disabled={busy}>
                            Delete
                          </button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Images Gallery */}
          {(kind === 'all' || kind === 'image') && (
            <div className="panel">
              <div className="panel-head">
                <h2>MEDIA &amp; SNAPSHOTS ({images.length})</h2>
                {images.length > 0 && (
                  <button className="btn sm sec" onClick={selectAllVisibleImages}>
                    {images.every(im => selImages[im.media_id]) ? 'Unselect All' : 'Select All Visible'}
                  </button>
                )}
              </div>
              {images.length === 0 ? (
                <div className="empty">No media images match your current filters.</div>
              ) : (
                <div className="gallery-grid">
                  {images.map(im => (
                    <div key={im.media_id} className={'media-card' + (selImages[im.media_id] ? ' selected' : '')}>
                      <div className="media-thumb-wrap" onClick={() => setPreviewItem(im)}>
                        <input type="checkbox" className="media-check"
                               checked={!!selImages[im.media_id]}
                               onClick={e => e.stopPropagation()}
                               onChange={() => toggleImg(im.media_id)} />
                        {im.exists_on_disk
                          ? <img src={im.url} alt={im.file_path} />
                          : <span className="muted">Missing on disk</span>}
                      </div>
                      <div className="media-body">
                        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                          <span className="badge">{im.scope}</span>
                          <span className={originBadgeClass(im.origin_category)}>{im.origin_label}</span>
                          {im.is_shared && <span className="pill appeared">shared ({im.ref_count} refs)</span>}
                        </div>
                        <strong>{im.object_name}</strong>
                        <div className="media-meta">
                          File: {im.file_path}<br />
                          Detection: {im.detection_id || 'unreferenced'}<br />
                          Camera: {im.camera_name || im.camera_id || '—'}<br />
                          When: {fmtTime(im.ts)} · Source: {im.source}
                        </div>
                        <div style={{ display: 'flex', gap: 8, marginTop: 'auto', paddingTop: 6 }}>
                          <button className="btn sm sec" onClick={() => setPreviewItem(im)}>Preview</button>
                          <button className="btn sm danger" disabled={busy}
                                  onClick={() => {
                                    setSelImages({ [im.media_id]: true })
                                    setConfirmModal({
                                      title: 'Permanently Delete Image?',
                                      body: im.is_shared
                                        ? `This file is shared by ${im.ref_count} records. ECHO will preserve the physical file if other records still reference it.`
                                        : `Delete "${im.file_path}" from storage?`,
                                      dangerLabel: 'Delete Image',
                                      onConfirm: () => runAction(
                                        () => api.deleteImages([im.media_id]),
                                        (res) => `Files deleted: ${res.deleted_files.length}. Shared preserved: ${res.preserved_shared.length}.`,
                                      ),
                                    })
                                  }}>
                            Delete
                          </button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}

      {/* Preview Modal */}
      {previewItem && (
        <div className="modal-backdrop" onClick={() => setPreviewItem(null)}>
          <div className="modal-box wide" onClick={e => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <h3>{previewItem.object_name || previewItem.file_path}</h3>
              <button className="btn sm sec" onClick={() => setPreviewItem(null)}>Close</button>
            </div>
            {previewItem.url ? (
              <img src={previewItem.url} alt="preview" style={{ width: '100%', maxHeight: 460, objectFit: 'contain', background: '#000', borderRadius: 8 }} />
            ) : (
              <div className="empty">No image preview available</div>
            )}
            <dl className="kv" style={{ marginTop: 12 }}>
              <dt>Detection ID</dt><dd>{previewItem.detection_id || '—'}</dd>
              <dt>Camera</dt><dd>{previewItem.camera_name || previewItem.camera_id || '—'}</dd>
              <dt>Timestamp</dt><dd>{fmtTime(previewItem.ts)}</dd>
              <dt>Source</dt><dd>{previewItem.source} ({previewItem.origin_label})</dd>
              {previewItem.file_path && <><dt>File Path</dt><dd>{previewItem.file_path}</dd></>}
              {previewItem.description && <><dt>Description</dt><dd>{previewItem.description}</dd></>}
            </dl>
          </div>
        </div>
      )}

      {/* Confirmation Modal */}
      {confirmModal && (
        <div className="modal-backdrop" onClick={() => !busy && setConfirmModal(null)}>
          <div className="modal-box" onClick={e => e.stopPropagation()}>
            <h3 style={{ marginBottom: 10, color: '#ff8e9e' }}>{confirmModal.title}</h3>
            <p className="muted" style={{ lineHeight: 1.5, marginBottom: 18 }}>{confirmModal.body}</p>
            <div style={{ display: 'flex', gap: 10, justifyContent: 'flex-end' }}>
              <button className="btn sm sec" onClick={() => setConfirmModal(null)} disabled={busy}>Cancel</button>
              <button className="btn sm danger" onClick={confirmModal.onConfirm} disabled={busy}>
                {busy ? 'Deleting…' : confirmModal.dangerLabel}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
