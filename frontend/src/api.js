const J = async (r) => {
  if (!r.ok) {
    let msg = `${r.status}`
    try {
      const body = await r.json()
      msg = body.detail || body.error || msg
    } catch {}
    throw new Error(msg)
  }
  return r.json()
}

const jsonPost = (url, body) => fetch(url, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
}).then(J)

const jsonPatch = (url, body) => fetch(url, {
  method: 'PATCH',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
}).then(J)

export const getEchoKey = () => {
  try { return localStorage.getItem('echo_api_key') || 'dev-key' }
  catch { return 'dev-key' }
}

export const setEchoKey = (key) => {
  try { localStorage.setItem('echo_api_key', key) } catch {}
}

const authFetch = (url, opts = {}) => fetch(url, {
  ...opts,
  headers: {
    'Content-Type': 'application/json',
    'X-Echo-Key': getEchoKey(),
    ...(opts.headers || {}),
  },
}).then(J)

export const api = {
  search: (query) => jsonPost('/api/search', { query }),
  events: (params = {}) => fetch('/api/events?' + new URLSearchParams(params)).then(J),
  event: (id) => fetch(`/api/events/${id}`).then(J),
  objects: () => fetch('/api/objects').then(J),
  objectHistory: (cls) => fetch(`/api/objects/${encodeURIComponent(cls)}/history`).then(J),
  cameras: () => fetch('/api/cameras').then(J),
  status: () => fetch('/api/system/status').then(J),
  trends: (params = {}) => fetch('/api/analytics/trends?' + new URLSearchParams(params)).then(J),
  compare: (body) => jsonPost('/api/compare', body),
  whatIf: (body) => jsonPost('/api/whatif', body),
  whatIfSimulate: (body) => jsonPost('/api/whatif/simulate', body),

  // Adaptive Physical World Memory
  observations: (params = {}) => fetch('/api/memory/observations?' + new URLSearchParams(params)).then(J),
  ingestObservation: (body) => jsonPost('/api/memory/observations/ingest', body),
  baselines: (params = {}) => fetch('/api/memory/baselines?' + new URLSearchParams(params)).then(J),
  learnBaseline: (body) => jsonPost('/api/memory/baselines/learn', body),
  updateBaseline: (id, body) => jsonPatch(`/api/memory/baselines/${encodeURIComponent(id)}`, body),
  deleteBaseline: (id) => fetch(`/api/memory/baselines/${encodeURIComponent(id)}`, { method: 'DELETE' }).then(J),
  addBaselineObject: (id, body) => jsonPost(`/api/memory/baselines/${encodeURIComponent(id)}/objects`, body),
  updateBaselineObject: (id, objRowId, body) =>
    jsonPatch(`/api/memory/baselines/${encodeURIComponent(id)}/objects/${objRowId}`, body),
  deleteBaselineObject: (id, objRowId) =>
    fetch(`/api/memory/baselines/${encodeURIComponent(id)}/objects/${objRowId}`, { method: 'DELETE' }).then(J),
  compareBaseline: (id, body = {}) => jsonPost(`/api/memory/baselines/${encodeURIComponent(id)}/compare`, body),

  // Reality Replay
  replayTimeline: (params = {}) => fetch('/api/replay/timeline?' + new URLSearchParams(params)).then(J),
  replayDiff: (body = {}) => jsonPost('/api/replay/diff', body),

  // Intelligent Object Protection
  zones: (params = {}) => fetch('/api/protection/zones?' + new URLSearchParams(params)).then(J),
  createZone: (body) => jsonPost('/api/protection/zones', body),
  protectedObjects: (params = {}) => fetch('/api/protection/objects?' + new URLSearchParams(params)).then(J),
  upsertProtectedObject: (body) => jsonPost('/api/protection/objects', body),
  patchProtectedObject: (id, body) => jsonPatch(`/api/protection/objects/${encodeURIComponent(id)}`, body),
  alerts: (params = {}) => fetch('/api/protection/alerts?' + new URLSearchParams(params)).then(J),
  ackAlert: (id, status = 'ACKNOWLEDGED') => jsonPost(`/api/protection/alerts/${encodeURIComponent(id)}/ack`, { status }),

  // Physical World Memory Graph
  memoryGraph: (params = {}) => fetch('/api/graph?' + new URLSearchParams(params)).then(J),
  objectGraph: (id) => fetch(`/api/graph/object/${encodeURIComponent(id)}`).then(J),
  rebuildGraph: () => jsonPost('/api/graph/rebuild', {}),

  // Detection & Media Manager
  mediaGallery: (params = {}) => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '' && v != null))
    return fetch('/api/media/gallery?' + new URLSearchParams(clean)).then(J)
  },
  deleteDetection: (kind, id, deleteUnsharedMedia = true) =>
    authFetch(`/api/media/detections/${encodeURIComponent(kind)}/${encodeURIComponent(id)}?delete_unshared_media=${deleteUnsharedMedia}`, {
      method: 'DELETE',
    }),
  bulkDeleteDetections: (items, deleteUnsharedMedia = true) =>
    authFetch('/api/media/detections/bulk-delete', {
      method: 'POST',
      body: JSON.stringify({ items, delete_unshared_media: deleteUnsharedMedia }),
    }),
  deleteImages: (mediaIds) =>
    authFetch('/api/media/images/delete', {
      method: 'POST',
      body: JSON.stringify({ media_ids: mediaIds }),
    }),
  clearTestingDetections: (cameraId = null, deleteUnsharedMedia = true) =>
    authFetch('/api/media/clear/testing-detections', {
      method: 'POST',
      body: JSON.stringify({ camera_id: cameraId || null, delete_unshared_media: deleteUnsharedMedia }),
    }),
  clearTestMedia: (cameraId = null) =>
    authFetch('/api/media/clear/test-media', {
      method: 'POST',
      body: JSON.stringify({ camera_id: cameraId || null }),
    }),

  // Person Tracking & Synchronized Video Memory
  recordings: (params = {}) => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '' && v != null))
    return fetch('/api/recordings?' + new URLSearchParams(clean)).then(J)
  },
  recording: (id) => fetch(`/api/recordings/${encodeURIComponent(id)}`).then(J),
  startRecording: (cameraId, fps = 4.0) =>
    jsonPost('/api/recordings/start', { camera_id: cameraId, fps }),
  stopRecording: (cameraId, recordingId = null) =>
    jsonPost('/api/recordings/stop', { camera_id: cameraId, recording_id: recordingId }),
  deleteRecording: (id, deleteTracks = false) =>
    authFetch(`/api/recordings/${encodeURIComponent(id)}?delete_tracks=${deleteTracks}`, {
      method: 'DELETE',
    }),
  trackedPeople: (params = {}) => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '' && v != null))
    return fetch('/api/person-tracking/people?' + new URLSearchParams(clean)).then(J)
  },
  personTimeline: (personUid) =>
    fetch(`/api/person-tracking/people/${encodeURIComponent(personUid)}`).then(J),
  personEvidence: (personUid, params = {}) => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '' && v != null))
    return fetch(`/api/person-tracking/people/${encodeURIComponent(personUid)}/evidence?${new URLSearchParams(clean)}`).then(J)
  },
  personInteractions: (params = {}) => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '' && v != null))
    return fetch('/api/person-tracking/interactions?' + new URLSearchParams(clean)).then(J)
  },
  personActivities: (params = {}) => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '' && v != null))
    return fetch('/api/person-tracking/activities?' + new URLSearchParams(clean)).then(J)
  },
  appearanceSearchUpload: (file, params = {}) =>
    new Promise((resolve, reject) => {
      const form = new FormData()
      form.append('file', file)
      Object.entries(params).forEach(([key, value]) => {
        if (value !== '' && value != null) form.append(key, String(value))
      })
      fetch('/api/appearance/search/upload', {
        method: 'POST',
        body: form,
        headers: { 'X-Echo-Key': getEchoKey() },
      }).then(async (response) => {
        const data = await response.json().catch(() => ({}))
        if (!response.ok) throw new Error(data.detail || data.error || 'Appearance search failed')
        resolve(data)
      }).catch(reject)
    }),
  appearanceSearchPerson: (body) =>
    jsonPost('/api/appearance/search/person', body),

  // Historical Video Import & Intelligence
  importedVideos: () => fetch('/api/videos/import').then(J),
  importedVideoDetail: (id, includeObservations = true) => fetch(
    `/api/videos/import/${encodeURIComponent(id)}?include_observations=${includeObservations}`
  ).then(J),
  importedVideoObservations: (id, params = {}) => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '' && v != null))
    return fetch(`/api/videos/import/${encodeURIComponent(id)}/observations?${new URLSearchParams(clean)}`).then(J)
  },
  uploadHistoricalVideo: (formData, onProgress = null) => new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/videos/import/upload')
    xhr.setRequestHeader('X-Echo-Key', getEchoKey())
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100))
      }
    }
    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText || '{}')
        if (xhr.status >= 200 && xhr.status < 300) resolve(data)
        else reject(new Error(data.detail || data.error || `HTTP ${xhr.status}`))
      } catch {
        reject(new Error(`HTTP ${xhr.status}`))
      }
    }
    xhr.onerror = () => reject(new Error('Network upload error'))
    xhr.send(formData)
  }),
  processImportedVideo: (id, body = {}) =>
    authFetch(`/api/videos/import/${encodeURIComponent(id)}/process`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  cancelImportedVideo: (id) =>
    authFetch(`/api/videos/import/${encodeURIComponent(id)}/cancel`, {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  deleteImportedVideo: (id) =>
    authFetch(`/api/videos/import/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  searchImportedVideo: (id, query) =>
    jsonPost(`/api/videos/import/${encodeURIComponent(id)}/search`, { query }),
}

export const fmtTime = (ts) => ts ? new Date(ts * 1000).toLocaleString([], {
  month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit',
}) : '—'
