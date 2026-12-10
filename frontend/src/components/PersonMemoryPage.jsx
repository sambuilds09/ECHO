import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, fmtTime, getEchoKey, setEchoKey } from '../api'

const IMPORT_SEARCH_EXAMPLES = [
  'What objects appeared in this video?',
  'How many people were visible?',
  'When did Person #1 enter the camera view?',
  'Where was the backpack last observed?',
  'Show the movement timeline.',
  'Find the last observation of a bottle.',
  'Show the relevant video frame.',
]

const fmtCaptureTime = (ts, rec) => {
  if (ts == null) return '—'
  if (rec?.source_type === 'imported' && ts < 86_400_000) {
    return `+${Number(ts).toFixed(1)}s`
  }
  return fmtTime(ts)
}

const parsePersonCommand = (input) => {
  const command = input.trim().replace(/[.!?]+$/, '').replace(/\s+/g, ' ')
  let match = command.match(/^track person\s*#?\s*(\d+)$/i)
  if (match) return { action: 'track', personNum: Number(match[1]) }
  match = command.match(/^stop tracking person\s*#?\s*(\d+)$/i)
  if (match) return { action: 'stop', personNum: Number(match[1]) }
  match = command.match(/^show person\s*#?\s*(\d+)'?s movement history$/i)
  if (match) return { action: 'history', personNum: Number(match[1]) }
  match = command.match(/^show person\s*#?\s*(\d+)'?s evidence frames$/i)
  if (match) return { action: 'evidence', personNum: Number(match[1]) }
  if (/^clear selected person$/i.test(command)) return { action: 'clear' }
  return null
}

const trajectorySvgPath = (points) => {
  if (!points.length) return ''
  const [firstX, firstY] = points[0]
  let path = `M ${firstX} ${firstY}`
  if (points.length === 1) return path
  if (points.length === 2) {
    const [lastX, lastY] = points[1]
    return `${path} L ${lastX} ${lastY}`
  }
  for (let index = 1; index < points.length - 1; index += 1) {
    const [x, y] = points[index]
    const [nextX, nextY] = points[index + 1]
    path += ` Q ${x} ${y} ${(x + nextX) / 2} ${(y + nextY) / 2}`
  }
  const [lastX, lastY] = points[points.length - 1]
  return `${path} T ${lastX} ${lastY}`
}

export default function PersonMemoryPage({ onDataChanged }) {
  const [cams, setCams] = useState([])
  const [camFilter, setCamFilter] = useState('')
  const [liveRecordings, setLiveRecordings] = useState([])
  const [importedVideos, setImportedVideos] = useState([])
  const [selectedRec, setSelectedRec] = useState(null)
  const [people, setPeople] = useState([])
  const [selectedPersonUid, setSelectedPersonUid] = useState(null)
  const [timeline, setTimeline] = useState(null)
  const [interactions, setInteractions] = useState([])
  const [personCommand, setPersonCommand] = useState('')
  const [personCommandMessage, setPersonCommandMessage] = useState(null)
  const [unavailablePersonLabel, setUnavailablePersonLabel] = useState(null)
  const [personEvidence, setPersonEvidence] = useState(null)
  const [personEvidenceLoading, setPersonEvidenceLoading] = useState(false)
  const [appearanceSearchBusy, setAppearanceSearchBusy] = useState(false)
  const [appearanceSearchResult, setAppearanceSearchResult] = useState(null)
  const [appearanceSearchError, setAppearanceSearchError] = useState(null)

  // Playback
  const [playOffset, setPlayOffset] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [showDetections, setShowDetections] = useState(true)
  const [showTrajectory, setShowTrajectory] = useState(true)
  const [observations, setObservations] = useState([])
  const [observationList, setObservationList] = useState([])
  const [observationListTotal, setObservationListTotal] = useState(0)
  const [observationListNextOffset, setObservationListNextOffset] = useState(null)
  const [observationListLoading, setObservationListLoading] = useState(false)
  const [videoDimensions, setVideoDimensions] = useState(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState(null)
  const [echoKey, setKeyState] = useState(getEchoKey())
  const videoRef = useRef(null)
  const pendingSeekRef = useRef(null)
  const observationWindowRef = useRef(null)
  const observationRequestRef = useRef(0)
  const observationPendingRef = useRef(null)
  const timelineRequestRef = useRef(0)
  const evidenceRequestRef = useRef(0)

  // Historical Video Upload state
  const [uploadFile, setUploadFile] = useState(null)
  const [impCamName, setImpCamName] = useState('')
  const [impZoneName, setImpZoneName] = useState('')
  const [impCaptureDt, setImpCaptureDt] = useState('')
  const [impProcessFps, setImpProcessFps] = useState('2.0')
  const [uploading, setUploading] = useState(false)
  const [uploadPct, setUploadPct] = useState(0)

  // Scoped video search state
  const [videoQuery, setVideoQuery] = useState('')
  const [videoSearchRes, setVideoSearchRes] = useState(null)
  const [videoSearchBusy, setVideoSearchBusy] = useState(false)

  const selectedIdRef = useRef(null)
  selectedIdRef.current = selectedRec?.recording_id || null
  const selectedPersonUidRef = useRef(null)
  selectedPersonUidRef.current = selectedPersonUid

  const updateSelectedPersonUid = (personUid) => {
    selectedPersonUidRef.current = personUid
    setSelectedPersonUid(personUid)
  }

  const loadObservationWindow = useCallback(async (recordingId, currentOffset, duration, force = false) => {
    if (!recordingId) return
    const cached = observationWindowRef.current
    if (!force && cached?.recordingId === recordingId
      && currentOffset >= cached.fromOffsetS && currentOffset <= cached.toOffsetS) return

    const pending = observationPendingRef.current
    if (!force && pending?.recordingId === recordingId
      && currentOffset >= pending.fromOffsetS && currentOffset <= pending.toOffsetS) return

    const fromOffsetS = Math.max(0, currentOffset - 2)
    const toOffsetS = Math.min(Math.max(0, duration), currentOffset + 2)
    const requestId = ++observationRequestRef.current
    observationPendingRef.current = { recordingId, fromOffsetS, toOffsetS, requestId }
    try {
      const loaded = []
      let offset = 0
      let page
      do {
        page = await api.importedVideoObservations(recordingId, {
          from_offset_s: fromOffsetS,
          to_offset_s: toOffsetS,
          limit: 200,
          offset,
        })
        loaded.push(...page.observations)
        offset = page.next_offset
      } while (page.has_more && requestId === observationRequestRef.current)

      if (requestId === observationRequestRef.current && selectedIdRef.current === recordingId) {
        const window = { recordingId, fromOffsetS, toOffsetS }
        observationWindowRef.current = window
        setObservations(loaded)
      }
    } catch (e) {
      if (requestId === observationRequestRef.current) {
        setMsg(`Failed to load detections for playback: ${e.message}`)
      }
    } finally {
      if (observationPendingRef.current?.requestId === requestId) {
        observationPendingRef.current = null
      }
    }
  }, [])

  const loadObservationPage = useCallback(async (recordingId, offset = 0, append = false) => {
    if (!recordingId) return
    setObservationListLoading(true)
    try {
      const page = await api.importedVideoObservations(recordingId, { limit: 30, offset })
      if (selectedIdRef.current !== recordingId) return
      setObservationList((prev) => append ? [...prev, ...page.observations] : page.observations)
      setObservationListTotal(page.total)
      setObservationListNextOffset(page.next_offset)
    } catch (e) {
      setMsg(`Failed to load observation page: ${e.message}`)
    } finally {
      setObservationListLoading(false)
    }
  }, [])

  const loadPersonEvidencePage = async (person, offset = 0, append = false) => {
    if (!person?.person_uid || !person.recording_id) return
    const requestId = ++evidenceRequestRef.current
    setPersonEvidenceLoading(true)
    try {
      const page = await api.personEvidence(person.person_uid, { limit: 30, offset })
      if (requestId !== evidenceRequestRef.current
        || selectedIdRef.current !== person.recording_id
        || selectedPersonUidRef.current !== person.person_uid) return
      if (page.recording_id !== person.recording_id || page.person_uid !== person.person_uid) {
        throw new Error('The evidence response does not match the selected recording and person.')
      }
      setPersonEvidence((previous) => {
        const existing = append && previous?.personUid === person.person_uid
          ? previous.evidenceFrames
          : []
        const frames = new Map(existing.map((frame) => [frame.observation_id, frame]))
        for (const frame of page.evidence_frames) frames.set(frame.observation_id, frame)
        return {
          personUid: person.person_uid,
          recordingId: person.recording_id,
          personLabel: person.person_label,
          evidenceFrames: Array.from(frames.values()),
          observationsScanned: offset + page.observations_scanned,
          observationsTotal: page.observations_total,
          nextOffset: page.next_offset,
        }
      })
      setPersonCommandMessage(
        page.evidence_frames.length
          ? `Loaded ${page.evidence_frames.length} evidence frame(s) for ${person.person_label}.`
          : page.has_more
            ? `No ${person.person_label} evidence in this page; more observations are available.`
            : `No persisted evidence frames are available for ${person.person_label}.`
      )
    } catch (e) {
      if (requestId === evidenceRequestRef.current) {
        setPersonCommandMessage(`Failed to load evidence frames: ${e.message}`)
      }
    } finally {
      if (requestId === evidenceRequestRef.current) setPersonEvidenceLoading(false)
    }
  }

  const loadAll = async () => {
    try {
      const scopeRecordingId = selectedIdRef.current
      const liveParams = { source_type: 'live', ...(camFilter ? { camera_id: camFilter } : {}) }
      const [cRes, liveRes, impRes, pRes, iRes] = await Promise.all([
        api.cameras(),
        api.recordings(liveParams),
        api.importedVideos(),
        api.trackedPeople(
          scopeRecordingId
            ? { recording_id: scopeRecordingId }
            : (camFilter ? { camera_id: camFilter } : {})
        ),
        api.personInteractions(
          scopeRecordingId
            ? { recording_id: scopeRecordingId }
            : (camFilter ? { camera_id: camFilter } : {})
        ),
      ])
      setCams(cRes)
      const lives = liveRes.recordings || []
      const imps = impRes.videos || []
      setLiveRecordings(lives)
      setImportedVideos(imps)
      if (scopeRecordingId === selectedIdRef.current) {
        setPeople(pRes.people || [])
        setInteractions(iRes.interactions || [])
      }

      const curId = selectedIdRef.current
      if (!curId) {
        const first = imps[0] || lives[0]
        if (first) {
          const detail = first.source_type === 'imported'
            ? await api.importedVideoDetail(first.recording_id, false)
            : await api.recording(first.recording_id)
          setSelectedRec(detail)
          setPeople(detail.people || [])
          setInteractions(detail.interactions || [])
        }
      } else {
        const isImp = imps.some((v) => v.recording_id === curId)
        const detail = isImp
          ? await api.importedVideoDetail(curId, false).catch(() => null)
          : await api.recording(curId).catch(() => null)
        if (detail) setSelectedRec(detail)
      }
    } catch (e) {
      setMsg(`Failed to load tracking memory: ${e.message}`)
    }
  }

  useEffect(() => {
    loadAll()
    const poll = setInterval(loadAll, 2500)
    return () => clearInterval(poll)
  }, [camFilter, selectedRec?.recording_id])

  useEffect(() => {
    const requestId = ++timelineRequestRef.current
    const recordingId = selectedRec?.recording_id
    if (!selectedPersonUid || !recordingId) {
      setTimeline(null)
      return
    }
    setTimeline(null)
    api.personTimeline(selectedPersonUid)
      .then((result) => {
        if (requestId !== timelineRequestRef.current) return
        if (result.person?.person_uid !== selectedPersonUid
          || result.recording?.recording_id !== recordingId) {
          setTimeline(null)
          setPersonCommandMessage('Selected person data does not belong to this recording.')
          return
        }
        setTimeline(result)
      })
      .catch((e) => {
        if (requestId !== timelineRequestRef.current) return
        setTimeline(null)
        setPersonCommandMessage(`Failed to load person history: ${e.message}`)
      })
    return () => {
      timelineRequestRef.current += 1
    }
  }, [selectedPersonUid, selectedRec?.recording_id])

  useEffect(() => {
    observationRequestRef.current += 1
    observationPendingRef.current = null
    observationWindowRef.current = null
    setObservations([])
    setObservationList([])
    setObservationListTotal(0)
    setObservationListNextOffset(null)
    setVideoDimensions(null)
    if (selectedRec?.source_type !== 'imported') return

    const recordingId = selectedRec.recording_id
    const duration = Number(selectedRec.duration_s || 0)
    loadObservationWindow(recordingId, playOffset, duration, true)
    loadObservationPage(recordingId, 0, false)
  }, [
    selectedRec?.recording_id,
    selectedRec?.source_type,
    selectedRec?.duration_s,
    loadObservationWindow,
    loadObservationPage,
  ])

  useEffect(() => {
    if (!playing || !selectedRec || selectedRec.source_type === 'imported') return
    const dur = Math.max(0.5, Number(selectedRec.duration_s || 0))
    const timer = setInterval(() => {
      setPlayOffset((prev) => {
        const next = prev + 0.25
        if (next >= dur) {
          setPlaying(false)
          return dur
        }
        return Number(next.toFixed(2))
      })
    }, 250)
    return () => {
      clearInterval(timer)
    }
  }, [playing, selectedRec?.recording_id, selectedRec?.source_type, selectedRec?.duration_s])

  const selectRecording = async (recId, sourceType = 'live', seekOffset = 0) => {
    videoRef.current?.pause()
    setPlaying(false)
    updateSelectedPersonUid(null)
    setPeople([])
    setInteractions([])
    setTimeline(null)
    setUnavailablePersonLabel(null)
    setPersonCommandMessage(null)
    evidenceRequestRef.current += 1
    setPersonEvidence(null)
    setPersonEvidenceLoading(false)
    pendingSeekRef.current = Math.max(0, Number(seekOffset || 0))
    setPlayOffset(pendingSeekRef.current)
    setVideoSearchRes(null)
    try {
      const detail = sourceType === 'imported'
        ? await api.importedVideoDetail(recId, false)
        : await api.recording(recId)
      setSelectedRec(detail)
      setPeople(detail.people || [])
      setInteractions(detail.interactions || [])
    } catch (e) {
      setMsg(`Could not load video: ${e.message}`)
    }
  }

  const liveCameras = cams.filter((c) => !String(c.camera_id).startsWith('imp_'))
  const targetCameraId = camFilter || liveCameras[0]?.camera_id || 'cam_01'
  const activeRecOnTarget = liveRecordings.find(
    (r) => r.camera_id === targetCameraId && r.status === 'recording'
  )
  const availablePeople = useMemo(() => people.filter((person) =>
    person.recording_id === selectedRec?.recording_id
    && (!selectedRec?.session_id || person.session_id === selectedRec.session_id)
  ), [people, selectedRec?.recording_id, selectedRec?.session_id])
  const selectedPerson = availablePeople.find((person) =>
    person.person_uid === selectedPersonUid
  ) || null

  const runPersonAppearanceSearch = async () => {
    if (!selectedPerson) return
    setAppearanceSearchBusy(true)
    setAppearanceSearchError(null)
    setAppearanceSearchResult(null)
    try {
      setAppearanceSearchResult(await api.appearanceSearchPerson({
        person_uid: selectedPerson.person_uid,
        limit: 20,
        offset: 0,
      }))
    } catch (error) {
      setAppearanceSearchError(error.message)
    } finally {
      setAppearanceSearchBusy(false)
    }
  }

  const handleStartRec = async () => {
    setBusy(true); setMsg(null)
    try {
      const rec = await api.startRecording(targetCameraId)
      setMsg(`Live recording started: ${rec.recording_id} on ${targetCameraId}`)
      await loadAll()
      await selectRecording(rec.recording_id, 'live')
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Start failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleStopRec = async () => {
    setBusy(true); setMsg(null)
    try {
      const rec = await api.stopRecording(targetCameraId, activeRecOnTarget?.recording_id)
      setMsg(`Live recording saved: ${rec.recording_id} (${rec.frame_count} frames, ${rec.duration_s}s)`)
      await loadAll()
      await selectRecording(rec.recording_id, 'live')
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Stop failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleDeleteLiveRec = async (recId) => {
    if (!window.confirm(`Permanently delete local live recording ${recId}?`)) return
    setBusy(true); setMsg(null)
    try {
      await api.deleteRecording(recId, false)
      setMsg(`Deleted live recording ${recId}`)
      if (selectedRec?.recording_id === recId) {
        setSelectedRec(null); setPlaying(false)
      }
      await loadAll()
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Delete failed (check X-Echo-Key): ${e.message}`)
    }
    setBusy(false)
  }

  // Historical Video actions
  const handleUploadVideo = async (e) => {
    e.preventDefault()
    if (!uploadFile) { setMsg('Select an MP4, AVI, MOV, or MKV file first.'); return }
    setUploading(true); setUploadPct(0); setMsg(null)
    try {
      const fd = new FormData()
      fd.append('file', uploadFile)
      if (impCamName.trim()) fd.append('camera_name', impCamName.trim())
      if (impZoneName.trim()) fd.append('zone_name', impZoneName.trim())
      if (impCaptureDt.trim()) fd.append('capture_ts', impCaptureDt.trim())
      fd.append('auto_process', 'true')
      if (impProcessFps.trim()) fd.append('process_fps', impProcessFps.trim())

      const rec = await api.uploadHistoricalVideo(fd, setUploadPct)
      setMsg(`Uploaded & queued ${rec.recording_id} (${rec.original_filename})`)
      setUploadFile(null)
      await loadAll()
      await selectRecording(rec.recording_id, 'imported')
      if (onDataChanged) onDataChanged()
    } catch (err) {
      setMsg(`Upload failed: ${err.message}`)
    }
    setUploading(false)
  }

  const handleReprocess = async (recId, force = false) => {
    setBusy(true); setMsg(null)
    try {
      await api.processImportedVideo(recId, {
        process_fps: Number(impProcessFps) || 2.0,
        force,
      })
      setMsg(`Processing started for ${recId}`)
      await loadAll()
    } catch (e) {
      setMsg(`Process failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleCancelImport = async (recId) => {
    setBusy(true); setMsg(null)
    try {
      await api.cancelImportedVideo(recId)
      setMsg(`Cancelled processing for ${recId}`)
      await loadAll()
    } catch (e) {
      setMsg(`Cancel failed: ${e.message}`)
    }
    setBusy(false)
  }

  const handleDeleteImport = async (recId) => {
    if (!window.confirm(`Permanently delete imported video ${recId} and all its isolated observations & tracks?`)) return
    setBusy(true); setMsg(null)
    try {
      await api.deleteImportedVideo(recId)
      setMsg(`Deleted imported video ${recId} and isolated session records.`)
      if (selectedRec?.recording_id === recId) {
        setSelectedRec(null); setPlaying(false); setVideoSearchRes(null)
      }
      await loadAll()
      if (onDataChanged) onDataChanged()
    } catch (e) {
      setMsg(`Delete failed (check X-Echo-Key): ${e.message}`)
    }
    setBusy(false)
  }

  const runVideoSearch = async (qOverride = null) => {
    if (!selectedRec || selectedRec.source_type !== 'imported') return
    const q = qOverride ?? videoQuery
    if (!q.trim()) return
    setVideoQuery(q)
    setVideoSearchBusy(true)
    try {
      const res = await api.searchImportedVideo(selectedRec.recording_id, q)
      setVideoSearchRes(res)
    } catch (e) {
      setVideoSearchRes({ answer: `Search error: ${e.message}`, results: [] })
    }
    setVideoSearchBusy(false)
  }

  const jumpToOffset = async (offsetS, recId = null, sourceType = null) => {
    if (recId && (!selectedRec || selectedRec.recording_id !== recId)) {
      const st = sourceType || (importedVideos.some((v) => v.recording_id === recId) ? 'imported' : 'live')
      await selectRecording(recId, st, offsetS)
      return
    }
    const duration = Number(selectedRec?.duration_s || 0)
    const offset = Math.max(0, Math.min(Number(offsetS || 0), duration))
    setPlaying(false)
    if (selectedRec?.source_type === 'imported') {
      videoRef.current?.pause()
      pendingSeekRef.current = offset
      if (videoRef.current && videoRef.current.readyState >= 1) {
        videoRef.current.currentTime = offset
        pendingSeekRef.current = null
      }
      setPlayOffset(offset)
      loadObservationWindow(selectedRec.recording_id, offset, duration, true)
      return
    }
    setPlayOffset(offset)
  }

  const currentPts = useMemo(() => {
    if (!selectedPerson || !Array.isArray(timeline?.points)
      || timeline.person?.person_uid !== selectedPerson.person_uid
      || timeline.recording?.recording_id !== selectedRec?.recording_id) {
      return { path: [], active: null, status: null }
    }
    const pts = timeline.points
    const recStart = selectedRec?.start_ts || 0
    const fps = Number(selectedRec?.processing_fps || selectedRec?.fps || 2)
    const tolerance = Math.max(0.25, 0.55 / fps)
    const path = []
    let active = null
    let activeIndex = -1
    let bestDiff = Infinity
    for (let index = 0; index < pts.length; index += 1) {
      const p = pts[index]
      const offset = p.video_offset_s ?? (p.ts - recStart)
      if (offset <= playOffset + 0.001) path.push(p)
      const d = Math.abs(offset - playOffset)
      if (d < bestDiff) {
        bestDiff = d
        active = p
        activeIndex = index
      }
    }
    const activePoint = bestDiff <= tolerance ? active : null
    const person = timeline.person
    const lastOffset = pts.length
      ? (pts[pts.length - 1].video_offset_s ?? pts[pts.length - 1].ts - recStart)
      : Number(person.last_seen_ts || recStart) - recStart
    const completedOffset = person.exit_ts != null
      ? Number(person.exit_ts) - recStart
      : (person.status === 'LEFT' ? lastOffset + tolerance : null)
    let status = 'TEMPORARILY LOST'
    if (completedOffset != null && playOffset >= completedOffset - 0.001) {
      status = 'COMPLETED'
    } else if (activePoint && activeIndex > 0) {
      const priorOffset = pts[activeIndex - 1].video_offset_s
        ?? (pts[activeIndex - 1].ts - recStart)
      status = (activePoint.video_offset_s ?? (activePoint.ts - recStart)) - priorOffset
        > Math.max(0.75, 1.5 / fps)
        ? 'RESUMED'
        : 'TRACKING'
    } else if (activePoint) {
      status = 'TRACKING'
    }
    return { path, active: activePoint, status }
  }, [timeline, playOffset, selectedPerson?.person_uid, selectedRec?.recording_id,
    selectedRec?.start_ts, selectedRec?.processing_fps, selectedRec?.fps])

  const overlayDetections = useMemo(() => {
    if (selectedPerson) {
      if (!currentPts.active) return []
      return [{
        object_class: 'person',
        label: selectedPerson.person_label,
        confidence: currentPts.active.confidence,
        bbox: currentPts.active.bbox,
      }]
    }
    if (!observations.length) return []
    let closest = observations[0]
    let bestDiff = Math.abs((closest.video_offset_s ?? 0) - playOffset)
    for (const observation of observations) {
      const offset = observation.video_offset_s ?? 0
      const diff = Math.abs(offset - playOffset)
      if (diff < bestDiff) {
        bestDiff = diff
        closest = observation
      }
    }
    const processFps = Number(selectedRec?.processing_fps || 2)
    if (bestDiff > Math.max(0.15, 0.55 / processFps)) return []
    return (closest.objects || []).filter((object) =>
      Array.isArray(object.bbox) && object.bbox.length >= 4
    )
  }, [observations, playOffset, selectedRec?.processing_fps,
    selectedPerson, currentPts.active])

  const clearPersonSelection = (message = 'Selected person cleared.') => {
    updateSelectedPersonUid(null)
    setTimeline(null)
    setUnavailablePersonLabel(null)
    evidenceRequestRef.current += 1
    setPersonEvidence(null)
    setPersonEvidenceLoading(false)
    setPersonCommandMessage(message)
  }

  const choosePerson = (person, message = null) => {
    if (!selectedRec || person?.recording_id !== selectedRec.recording_id
      || (selectedRec.session_id && person.session_id !== selectedRec.session_id)) {
      setPersonCommandMessage('That person is not available in the selected recording/session.')
      return false
    }
    updateSelectedPersonUid(person.person_uid)
    setUnavailablePersonLabel(null)
    evidenceRequestRef.current += 1
    setPersonEvidence(null)
    setPersonEvidenceLoading(false)
    setPersonCommandMessage(message || `${person.person_label} selected in ${selectedRec.recording_id}.`)
    return true
  }

  const handlePersonCommand = (event) => {
    event.preventDefault()
    const parsed = parsePersonCommand(personCommand)
    setPersonCommand('')
    if (!parsed) {
      setPersonCommandMessage(
        "Command not recognized. Try Track Person #1, Stop tracking Person #1, Clear selected person, or show a person's history/evidence."
      )
      return
    }
    if (!selectedRec) {
      setPersonCommandMessage('Select a recording before entering a person-tracking command.')
      return
    }
    if (parsed.action === 'clear') {
      clearPersonSelection()
      return
    }
    const person = availablePeople.find((item) =>
      item.person_num === parsed.personNum
      && item.recording_id === selectedRec.recording_id
      && (!selectedRec.session_id || item.session_id === selectedRec.session_id)
    )
    if (!person) {
      const label = `Person #${parsed.personNum}`
      setUnavailablePersonLabel(label)
      setPersonCommandMessage(
        `${label} is UNAVAILABLE in recording ${selectedRec.recording_id}. Choose one of the listed people.`
      )
      return
    }
    if (parsed.action === 'stop') {
      if (person.person_uid !== selectedPersonUid) {
        setPersonCommandMessage(
          `${person.person_label} is not the selected person; no other track was changed.`
        )
        return
      }
      clearPersonSelection(`${person.person_label} tracking selection stopped.`)
      return
    }
    const actionMessage = parsed.action === 'history'
      ? `Showing persisted movement history for ${person.person_label}.`
      : parsed.action === 'evidence'
        ? `Loading persisted evidence frames for ${person.person_label}.`
        : `Tracking ${person.person_label} in recording ${selectedRec.recording_id}.`
    if (choosePerson(person, actionMessage) && parsed.action === 'evidence') {
      loadPersonEvidencePage(person)
    }
  }

  const frameUrl = selectedRec && selectedRec.source_type !== 'imported'
    ? `/api/recordings/${encodeURIComponent(selectedRec.recording_id)}/frame?t=${playOffset.toFixed(2)}`
    : null

  const isSelectedImported = selectedRec?.source_type === 'imported'
  const overlayWidth = videoDimensions?.width || selectedRec?.width || 640
  const overlayHeight = videoDimensions?.height || selectedRec?.height || 360

  const syncImportedPlayhead = (video) => {
    const offset = Number(video.currentTime || 0)
    setPlayOffset(offset)
    if (selectedRec?.source_type === 'imported') {
      loadObservationWindow(selectedRec.recording_id, offset, Number(selectedRec.duration_s || video.duration || 0))
    }
  }

  const handleVideoLoadedMetadata = (event) => {
    const video = event.currentTarget
    setVideoDimensions({
      width: video.videoWidth || selectedRec?.width || 640,
      height: video.videoHeight || selectedRec?.height || 360,
    })
    if (pendingSeekRef.current != null) {
      const duration = Number.isFinite(video.duration) ? video.duration : Number(selectedRec?.duration_s || 0)
      video.currentTime = Math.max(0, Math.min(pendingSeekRef.current, duration))
      pendingSeekRef.current = null
    }
    syncImportedPlayhead(video)
    loadObservationWindow(
      selectedRec.recording_id,
      video.currentTime,
      Number(selectedRec.duration_s || video.duration || 0),
      true
    )
  }

  const handlePlaybackToggle = () => {
    if (isSelectedImported) {
      const video = videoRef.current
      if (!video) return
      if (video.paused) {
        video.play().catch((e) => setMsg(`Video playback failed: ${e.message}`))
      } else {
        video.pause()
      }
      return
    }
    setPlaying((value) => !value)
  }

  const handlePlaybackSeek = (value) => {
    const offset = Math.max(0, Math.min(Number(value), Number(selectedRec?.duration_s || 0)))
    setPlaying(false)
    if (isSelectedImported) {
      videoRef.current?.pause()
      pendingSeekRef.current = offset
      if (videoRef.current && videoRef.current.readyState >= 1) {
        videoRef.current.currentTime = offset
        pendingSeekRef.current = null
      }
      setPlayOffset(offset)
      loadObservationWindow(selectedRec.recording_id, offset, Number(selectedRec.duration_s || 0))
      return
    }
    setPlayOffset(offset)
  }

  return (
    <div>
      <div className="card" style={{ marginBottom: 16, borderColor: 'var(--accent2)' }}>
        <strong>Privacy &amp; Safety</strong>
        <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>
          ECHO assigns camera-session-local tracking IDs (<code>Person #1</code>, <code>Person #2</code>) from YOLO + ByteTrack.
          Imported videos run in isolated per-video sessions — no facial recognition, no identity inference, and no cross-video/cross-camera identity merging.
        </p>
      </div>

      {/* Live Controls Bar */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
          <span className="section-title" style={{ margin: 0 }}>LIVE RECORDINGS · Controls</span>
          <select
            value={camFilter}
            onChange={(e) => setCamFilter(e.target.value)}
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px' }}
          >
            <option value="">All / default ({liveCameras[0]?.camera_id || 'cam_01'})</option>
            {liveCameras.map((c) => (
              <option key={c.camera_id} value={c.camera_id}>{c.name} ({c.camera_id})</option>
            ))}
          </select>

          {!activeRecOnTarget ? (
            <button className="btn" onClick={handleStartRec} disabled={busy}>
              ● Start Live Recording ({targetCameraId})
            </button>
          ) : (
            <button
              className="btn"
              style={{ background: '#ff5a5a', color: '#fff' }}
              onClick={handleStopRec}
              disabled={busy}
            >
              ■ Stop Live Recording ({activeRecOnTarget.frame_count} frames)
            </button>
          )}

          <div style={{ marginLeft: 'auto', display: 'flex', gap: 8, alignItems: 'center' }}>
            <label className="muted" style={{ fontSize: 12 }}>API Key (X-Echo-Key):</label>
            <input
              type="password"
              value={echoKey}
              onChange={(e) => { setKeyState(e.target.value); setEchoKey(e.target.value) }}
              style={{ width: 120, background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 6, padding: '4px 8px', fontSize: 12 }}
            />
          </div>
        </div>
        {msg && <div className="muted" style={{ marginTop: 8, fontSize: 12 }}>{msg}</div>}
      </div>

      {/* Historical Videos Upload & List */}
      <div className="card" style={{ marginBottom: 16, borderColor: 'var(--accent)' }}>
        <h3 style={{ marginBottom: 10 }}>
          HISTORICAL VIDEOS · Import &amp; Isolated Analysis{' '}
          <span className="badge type">IMPORTED VIDEOS</span>
        </h3>
        <form onSubmit={handleUploadVideo} style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', marginBottom: 12 }}>
          <input
            type="file"
            accept=".mp4,.avi,.mov,.mkv,video/mp4,video/x-msvideo,video/quicktime,video/x-matroska"
            onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
            style={{ fontSize: 12 }}
          />
          <input
            type="text"
            placeholder="Camera name (e.g. Lab Cam)"
            value={impCamName}
            onChange={(e) => setImpCamName(e.target.value)}
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 170 }}
          />
          <input
            type="text"
            placeholder="Location / zone (e.g. Desk)"
            value={impZoneName}
            onChange={(e) => setImpZoneName(e.target.value)}
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 160 }}
          />
          <input
            type="text"
            placeholder="Capture ISO time (optional)"
            value={impCaptureDt}
            onChange={(e) => setImpCaptureDt(e.target.value)}
            title="Optional original capture date/time (e.g. 2026-12-01T14:30:00Z). Leave blank to use relative video timeline."
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 190 }}
          />
          <input
            type="number"
            step="0.5"
            min="0.5"
            max="15"
            value={impProcessFps}
            onChange={(e) => setImpProcessFps(e.target.value)}
            title="Processing FPS"
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', width: 72 }}
          />
          <button className="btn" type="submit" disabled={uploading || busy}>
            {uploading ? `Uploading ${uploadPct}%…` : 'Upload & Process Video'}
          </button>
        </form>

        {uploading && (
          <div style={{ marginBottom: 10 }}>
            <div className="muted" style={{ fontSize: 12 }}>Uploading: {uploadPct}%</div>
            <div style={{ height: 6, background: 'var(--panel2)', borderRadius: 4, overflow: 'hidden', marginTop: 4 }}>
              <div style={{ width: `${uploadPct}%`, height: '100%', background: 'var(--accent)' }} />
            </div>
          </div>
        )}

        {importedVideos.length === 0 ? (
          <div className="empty">No historical videos imported yet. Supported formats: MP4, AVI, MOV, MKV.</div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 300, overflowY: 'auto' }}>
            {importedVideos.map((v) => {
              const activeProc = v.processing_status === 'queued' || v.processing_status === 'processing'
              return (
                <div
                  key={v.recording_id}
                  className={'tl-row' + (selectedRec?.recording_id === v.recording_id ? ' selected' : '')}
                  style={{
                    cursor: 'pointer',
                    borderColor: selectedRec?.recording_id === v.recording_id ? 'var(--accent)' : undefined,
                  }}
                  onClick={() => selectRecording(v.recording_id, 'imported')}
                >
                  <div style={{ flex: 1 }}>
                    <div>
                      <span className="badge" style={{ color: 'var(--accent2)' }}>IMPORTED VIDEO</span>
                      <strong>{v.original_filename || v.recording_id}</strong>{' '}
                      <span className="badge type">{v.processing_status}</span>
                      <span className="badge">{Math.round(v.processing_progress || 0)}%</span>
                      {v.zone_name && <span className="badge">{v.zone_name}</span>}
                    </div>
                    <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                      {v.recording_id} · Camera: {v.camera_name} · {v.width}×{v.height} @ {v.fps}fps · {v.duration_s}s ·{' '}
                      {v.capture_ts ? `Captured ${fmtTime(v.capture_ts)}` : 'Capture time unprovided (relative timeline)'} · Imported {fmtTime(v.import_ts)}
                    </div>
                    {activeProc && (
                      <div style={{ height: 5, background: 'var(--panel2)', borderRadius: 4, overflow: 'hidden', marginTop: 6 }}>
                        <div style={{ width: `${v.processing_progress || 0}%`, height: '100%', background: 'var(--accent)' }} />
                      </div>
                    )}
                    {v.processing_error && (
                      <div style={{ color: '#ff7b7b', fontSize: 12, marginTop: 4 }}>
                        Error: {v.processing_error}
                      </div>
                    )}
                    {v.analysis_summary && v.analysis_summary.extraction_status && (
                      <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                        Analysis: {v.analysis_summary.total_frames_processed || 0} frames ·{' '}
                        {v.analysis_summary.total_detections || 0} detections ·{' '}
                        {v.analysis_summary.person_tracks || 0} person tracks ·{' '}
                        {v.analysis_summary.object_tracks || 0} object tracks ·{' '}
                        {v.analysis_summary.observation_count || 0} observations ·{' '}
                        {v.analysis_summary.evidence_count || 0} evidence frames
                        {v.analysis_summary.extraction_status === 'NO_USEFUL_DETECTIONS'
                          ? ' · No usable detections found'
                          : ''}
                      </div>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }} onClick={(e) => e.stopPropagation()}>
                    {activeProc ? (
                      <button className="chip" onClick={() => handleCancelImport(v.recording_id)}>Cancel</button>
                    ) : (
                      <button
                        className="chip"
                        onClick={() => handleReprocess(v.recording_id, v.processing_status === 'completed')}
                      >
                        {v.processing_status === 'completed' ? 'Reprocess' : 'Process'}
                      </button>
                    )}
                    {v.video_url && <a href={v.video_url} download className="chip">Download</a>}
                    <button className="chip" onClick={() => handleDeleteImport(v.recording_id)}>Delete</button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Live Recordings list + Synchronized Video Player */}
      <div className="grid2">
        <div className="card">
          <h3>
            LIVE RECORDINGS ({liveRecordings.length}){' '}
            <span className="badge">LIVE RECORDINGS</span>
          </h3>
          {liveRecordings.length === 0 ? (
            <div className="empty">No live webcam recordings yet.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 360, overflowY: 'auto' }}>
              {liveRecordings.map((r) => (
                <div
                  key={r.recording_id}
                  className={'tl-row' + (selectedRec?.recording_id === r.recording_id ? ' selected' : '')}
                  style={{ cursor: 'pointer', borderColor: selectedRec?.recording_id === r.recording_id ? 'var(--accent)' : undefined }}
                  onClick={() => selectRecording(r.recording_id, 'live')}
                >
                  <div style={{ flex: 1 }}>
                    <div>
                      <span className="badge">LIVE RECORDING</span>
                      <strong>{r.recording_id}</strong>{' '}
                      <span className="badge type">{r.status}</span>
                      <span className="badge">{r.camera_id}</span>
                    </div>
                    <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                      {fmtTime(r.start_ts)} · {r.duration_s}s · {r.frame_count} frames
                    </div>
                  </div>
                  {r.video_url && (
                    <a href={r.video_url} download className="chip" onClick={(e) => e.stopPropagation()}>MP4</a>
                  )}
                  <button
                    className="chip"
                    onClick={(e) => { e.stopPropagation(); handleDeleteLiveRec(r.recording_id) }}
                  >
                    Delete
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>
            Synchronized Video Playback{' '}
            {selectedRec && (
              <>
                · {selectedRec.recording_id}{' '}
                <span className="badge">{isSelectedImported ? 'IMPORTED VIDEO' : 'LIVE RECORDING'}</span>
              </>
            )}
          </h3>
          {!selectedRec ? (
            <div className="empty">Select a live recording or imported video to scrub frames synchronized with timelines.</div>
          ) : (
            <div>
              <div style={{ position: 'relative', background: '#000', borderRadius: 10, overflow: 'hidden' }}>
                {selectedRec.frame_count > 0 ? (
                  isSelectedImported ? (
                    <video
                      key={selectedRec.recording_id}
                      ref={videoRef}
                      src={selectedRec.video_url}
                      controls
                      preload="metadata"
                      playsInline
                      onLoadedMetadata={handleVideoLoadedMetadata}
                      onTimeUpdate={(event) => syncImportedPlayhead(event.currentTarget)}
                      onSeeking={(event) => setPlayOffset(event.currentTarget.currentTime)}
                      onSeeked={(event) => syncImportedPlayhead(event.currentTarget)}
                      onPlay={() => setPlaying(true)}
                      onPause={(event) => {
                        setPlaying(false)
                        syncImportedPlayhead(event.currentTarget)
                      }}
                      onEnded={(event) => {
                        setPlaying(false)
                        syncImportedPlayhead(event.currentTarget)
                      }}
                      onError={() => setMsg('Could not decode the original video file in this browser.')}
                      style={{ width: '100%', display: 'block' }}
                    />
                  ) : (
                    <img
                      src={frameUrl}
                      alt={`Recording ${selectedRec.recording_id} @ ${playOffset}s`}
                      style={{ width: '100%', display: 'block' }}
                    />
                  )
                ) : (
                  <div className="empty">Video has 0 captured frames yet.</div>
                )}

                {selectedRec.frame_count > 0
                  && ((showDetections && overlayDetections.length > 0)
                    || (showTrajectory && currentPts.path.length > 0)) && (
                  <svg
                    viewBox={`0 0 ${overlayWidth} ${overlayHeight}`}
                    preserveAspectRatio="none"
                    style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
                  >
                    {showDetections && overlayDetections.map((object, index) => (
                      <g key={`${object.object_class || 'object'}-${index}`}>
                        <rect
                          x={object.bbox[0]}
                          y={object.bbox[1]}
                          width={object.bbox[2]}
                          height={object.bbox[3]}
                          fill={selectedPerson ? 'rgba(20,83,45,0.1)' : 'rgba(80,160,255,0.06)'}
                          stroke={selectedPerson ? '#14532d' : '#50a2ff'}
                          strokeWidth={selectedPerson ? '2.2' : '2'}
                          style={selectedPerson
                            ? { filter: 'drop-shadow(0 0 2px rgba(236,253,245,0.9)) drop-shadow(0 0 3px rgba(20,83,45,0.55))' }
                            : undefined}
                        />
                        <text
                          x={object.bbox[0]}
                          y={Math.max(12, object.bbox[1] - 4)}
                          fill="#ffffff"
                          stroke="#111827"
                          strokeWidth="3"
                          paintOrder="stroke"
                          fontSize="14"
                        >
                          {selectedPerson
                            ? `${selectedPerson.person_label} · ${currentPts.status || 'TRACKING'}`
                            : `${(object.label || object.object_class || 'object')}${object.confidence != null
                              ? ` ${Number(object.confidence).toFixed(2)}` : ''}`}
                        </text>
                      </g>
                    ))}
                    {showTrajectory && currentPts.path.length > 0 && (
                      <>
                        <path
                          d={trajectorySvgPath(currentPts.path.map((p) => p.centroid))}
                          fill="none"
                          stroke="#ecfdf5"
                          strokeWidth="3.2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          opacity="0.82"
                        />
                        <path
                          d={trajectorySvgPath(currentPts.path.map((p) => p.centroid))}
                          fill="none"
                          stroke="#14532d"
                          strokeWidth="1.7"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          style={{ filter: 'drop-shadow(0 0 2px rgba(20,83,45,0.55))' }}
                        />
                      </>
                    )}
                  </svg>
                )}
              </div>

              <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginTop: 10 }}>
                <button
                  className="btn"
                  style={{ padding: '6px 14px' }}
                  onClick={handlePlaybackToggle}
                  disabled={!selectedRec.frame_count}
                >
                  {playing ? '❚❚ Pause' : '▶ Play'}
                </button>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0.1, Number(selectedRec.duration_s || 0))}
                  step={0.25}
                  value={Math.min(playOffset, Number(selectedRec.duration_s || 0))}
                  onChange={(e) => handlePlaybackSeek(e.target.value)}
                  style={{ flex: 1 }}
                />
                <span className="muted" style={{ fontFamily: 'var(--mono)', fontSize: 12 }}>
                  {playOffset.toFixed(2)}s / {Number(selectedRec.duration_s || 0).toFixed(2)}s
                </span>
                <label style={{ fontSize: 12 }} className="muted">
                  <input
                    type="checkbox"
                    checked={showDetections}
                    onChange={(e) => setShowDetections(e.target.checked)}
                    style={{ marginRight: 4 }}
                  />
                  {selectedPerson ? 'Selected person box' : 'Detection boxes'}
                </label>
                <label style={{ fontSize: 12 }} className="muted">
                  <input
                    type="checkbox"
                    checked={showTrajectory}
                    onChange={(e) => setShowTrajectory(e.target.checked)}
                    style={{ marginRight: 4 }}
                  />
                  Person trajectory
                </label>
              </div>
              <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                Timeline position: {fmtCaptureTime(selectedRec.start_ts + playOffset, selectedRec)}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Search within selected Imported Video */}
      {isSelectedImported && (
        <div className="card" style={{ marginTop: 16 }}>
          <h3>Search Within Selected Imported Video · {selectedRec.original_filename || selectedRec.recording_id}</h3>
          <div style={{ display: 'flex', gap: 10, marginBottom: 10 }}>
            <input
              value={videoQuery}
              onChange={(e) => setVideoQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && runVideoSearch()}
              placeholder='e.g. "What objects appeared in this video?" or "Where was the backpack last observed?"'
              style={{ flex: 1, background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 10, padding: '10px 14px' }}
            />
            <button className="btn" onClick={() => runVideoSearch()} disabled={videoSearchBusy}>
              {videoSearchBusy ? 'Searching…' : 'Search Video'}
            </button>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 10 }}>
            {IMPORT_SEARCH_EXAMPLES.map((ex) => (
              <span key={ex} className="chip" onClick={() => runVideoSearch(ex)}>{ex}</span>
            ))}
          </div>
          {videoSearchRes && (
            <div style={{ background: 'var(--panel2)', padding: 12, borderRadius: 10 }}>
              <div>
                {videoSearchRes.provenance && <span className="badge type">{videoSearchRes.provenance}</span>}
                <span>{videoSearchRes.answer}</span>
              </div>
              {videoSearchRes.results?.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
                  {videoSearchRes.results.map((r, i) => (
                    <div key={i} className="tl-row">
                      <div style={{ flex: 1, fontSize: 13 }}>{r.description}</div>
                      {r.video_offset_s != null && (
                        <button
                          className="chip"
                          onClick={() => jumpToOffset(r.video_offset_s, selectedRec.recording_id, 'imported')}
                        >
                          Jump @ {Number(r.video_offset_s).toFixed(1)}s
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <div className="card" style={{ marginTop: 16 }}>
        <h3>Selective Person Tracking</h3>
        <form
          onSubmit={handlePersonCommand}
          style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}
        >
          <label htmlFor="person-tracking-command" className="muted" style={{ fontSize: 12 }}>
            Command
          </label>
          <input
            id="person-tracking-command"
            value={personCommand}
            onChange={(event) => setPersonCommand(event.target.value)}
            placeholder="Track Person #1"
            autoComplete="off"
            style={{ flex: '1 1 220px', minWidth: 180, background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '8px 10px' }}
          />
          <button type="submit" className="btn">Run command</button>
          <select
            aria-label="Select tracked person"
            value={selectedPersonUid || ''}
            onChange={(event) => {
              const person = availablePeople.find((item) => item.person_uid === event.target.value)
              if (!event.target.value) clearPersonSelection()
              else if (person) choosePerson(person)
            }}
            style={{ background: 'var(--panel2)', color: 'var(--text)', border: '1px solid var(--border)', borderRadius: 8, padding: '8px 10px' }}
          >
            <option value="">No person selected</option>
            {availablePeople.map((person) => (
              <option key={person.person_uid} value={person.person_uid}>{person.person_label}</option>
            ))}
          </select>
          <button type="button" className="chip" onClick={() => clearPersonSelection()}>
            Clear selected person
          </button>
        </form>
        <p className="muted" style={{ fontSize: 12, margin: '8px 0 0' }}>
          Commands: Track Person #1; Stop tracking Person #1; Clear selected person; Show Person #1&apos;s movement history/evidence frames.
        </p>
        {personCommandMessage && (
          <div role="status" aria-live="polite" style={{ marginTop: 8, fontSize: 13 }}>
            {unavailablePersonLabel && <span className="badge type">UNAVAILABLE · {unavailablePersonLabel}</span>}
            {personCommandMessage}
          </div>
        )}
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h3>Selected Person History</h3>
        {!selectedPerson ? (
          <div className="empty">
            {unavailablePersonLabel
              ? `${unavailablePersonLabel} does not exist in this recording.`
              : 'No person selected. Choose a tracked identity in this recording to view its persisted history.'}
          </div>
        ) : (
          <>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', marginBottom: 10 }}>
              <strong style={{ fontSize: 16 }}>{selectedPerson.person_label}</strong>
              <span className="badge type">{currentPts.status || (timeline ? 'TEMPORARILY LOST' : 'LOADING HISTORY')}</span>
              <span className="badge">{selectedRec.recording_id}</span>
            </div>
            <div className="muted" style={{ display: 'flex', flexWrap: 'wrap', gap: 12, fontSize: 13 }}>
              <span>First observed: {fmtCaptureTime(selectedPerson.first_seen_ts, selectedRec)}</span>
              <span>Last observed: {fmtCaptureTime(selectedPerson.last_seen_ts, selectedRec)}</span>
              <span>Track observations: {selectedPerson.point_count}</span>
              <span>Persisted trajectory samples: {timeline?.points?.length ?? 'Loading…'}</span>
              <span>Evidence frames loaded: {personEvidence?.personUid === selectedPerson.person_uid
                ? personEvidence.evidenceFrames.length : 0}</span>
            </div>
            <div style={{ marginTop: 10 }}>
              <button
                type="button"
                className="chip"
                disabled={personEvidenceLoading || !timeline}
                onClick={() => loadPersonEvidencePage(selectedPerson)}
              >
                {personEvidenceLoading ? 'Loading evidence…' : `Show ${selectedPerson.person_label}'s evidence frames`}
              </button>
              {personEvidence?.personUid === selectedPerson.person_uid && personEvidence.nextOffset != null && (
                <button
                  type="button"
                  className="chip"
                  disabled={personEvidenceLoading}
                  onClick={() => loadPersonEvidencePage(
                    selectedPerson,
                    personEvidence.nextOffset,
                    true
                  )}
                  style={{ marginLeft: 8 }}
                >
                  {personEvidenceLoading ? 'Loading…' : 'Load more evidence'}
                </button>
              )}
              <button
                type="button"
                className="chip"
                disabled={appearanceSearchBusy}
                onClick={runPersonAppearanceSearch}
              >
                {appearanceSearchBusy ? 'Searching appearance…' : 'Search visual similarity'}
              </button>
            </div>
            {appearanceSearchError && (
              <div className="empty" style={{ marginTop: 8 }}>{appearanceSearchError}</div>
            )}
            {appearanceSearchResult && (
              <div style={{ marginTop: 10 }}>
                <div className="muted" style={{ fontSize: 12, marginBottom: 8 }}>
                  {appearanceSearchResult.total} visual candidate(s) within the existing person recording/session scope.
                  Results are appearance candidates, not identity matches.
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))', gap: 8 }}>
                  {appearanceSearchResult.candidates.map((candidate) => (
                    <div key={candidate.observation_id} className="tl-row" style={{ display: 'block' }}>
                      <div style={{ position: 'relative' }}>
                        <img
                          src={candidate.snapshot_url}
                          alt="Visual similarity candidate"
                          loading="lazy"
                          style={{ width: '100%', maxHeight: 130, objectFit: 'cover', borderRadius: 6 }}
                        />
                        {candidate.bbox && candidate.frame_w && candidate.frame_h && (
                          <div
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
                      <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                        {candidate.camera_name || candidate.camera_id}
                      </div>
                      <div className="muted" style={{ fontSize: 12 }}>
                        {candidate.video_offset_s != null
                          ? `+${Number(candidate.video_offset_s).toFixed(1)}s`
                          : fmtCaptureTime(candidate.ts, selectedRec)}
                      </div>
                      <span className="badge" style={{ marginTop: 6 }}>
                        Visual similarity {Math.round(candidate.visual_similarity * 100)}%
                      </span>
                      {candidate.frame_url && (
                        <button
                          type="button"
                          className="chip"
                          style={{ display: 'block', marginTop: 6 }}
                          onClick={() => jumpToOffset(candidate.video_offset_s, candidate.recording_id, selectedRec.source_type)}
                        >
                          Open evidence
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
            {personEvidence?.personUid === selectedPerson.person_uid && (
              <>
                <div className="muted" style={{ marginTop: 8, fontSize: 12 }}>
                  Scanned {personEvidence.observationsScanned} of {personEvidence.observationsTotal} recording observations.
                  Evidence thumbnails are limited to persisted snapshots containing this person&apos;s labeled detection.
                </div>
                {personEvidence.evidenceFrames.length > 0 ? (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))', gap: 8, marginTop: 8 }}>
                    {personEvidence.evidenceFrames.map((frame) => (
                      <div key={frame.observation_id} className="tl-row" style={{ display: 'block' }}>
                        <img
                          src={frame.snapshot_url}
                          alt={`${selectedPerson.person_label} evidence at ${Number(frame.video_offset_s || 0).toFixed(2)} seconds`}
                          loading="lazy"
                          style={{ width: '100%', maxHeight: 130, objectFit: 'cover', borderRadius: 6 }}
                        />
                        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6, alignItems: 'center' }}>
                          <span className="muted">{fmtCaptureTime(frame.ts, selectedRec)}</span>
                          {frame.video_offset_s != null && (
                            <button
                              type="button"
                              className="chip"
                              onClick={() => jumpToOffset(frame.video_offset_s, frame.recording_id, selectedRec.source_type)}
                            >
                              Jump
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : personEvidence.nextOffset == null ? (
                  <div className="muted" style={{ marginTop: 8 }}>No persisted evidence frames were found for this person.</div>
                ) : null}
              </>
            )}
          </>
        )}
      </div>

      {/* Tracked People & Timeline */}
      <div className="grid2" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Tracked People in This Recording ({availablePeople.length})</h3>
          {availablePeople.length === 0 ? (
            <div className="empty">No tracked people stored for this scope yet.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 360, overflowY: 'auto' }}>
              {availablePeople.map((p) => (
                <div
                  key={p.person_uid}
                  className="tl-row"
                  role="button"
                  tabIndex={0}
                  aria-pressed={selectedPersonUid === p.person_uid}
                  style={{ cursor: 'pointer', borderColor: selectedPersonUid === p.person_uid ? 'var(--accent)' : undefined }}
                  onClick={() => choosePerson(p)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault()
                      choosePerson(p)
                    }
                  }}
                >
                  <div style={{ flex: 1 }}>
                    <div>
                      <strong>{p.person_label}</strong>{' '}
                      <span className="badge type">
                        {selectedPersonUid === p.person_uid
                          ? (currentPts.status || 'LOADING HISTORY')
                          : p.status}
                      </span>
                      <span className="badge">{p.camera_id}</span>
                      {p.reassociation_count > 0 && (
                        <span className="badge">occlusion recovered ×{p.reassociation_count}</span>
                      )}
                      {selectedPersonUid === p.person_uid && timeline && (() => {
                        const latest = [...(timeline.timeline_events || [])]
                          .reverse()
                          .find((ev) => ev.kind === 'activity')
                        return latest ? (
                          <span className="badge" title={`Model: ${latest.model_version || 'unknown'}`}>
                            Activity: {String(latest.activity || 'unknown').toUpperCase()} · {Math.round((latest.confidence || 0) * 100)}%
                          </span>
                        ) : null
                      })()}
                    </div>
                    <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                      {fmtCaptureTime(p.first_seen_ts, selectedRec)} → {fmtCaptureTime(p.last_seen_ts, selectedRec)} · {p.visible_duration_s}s · ~{p.distance_px}px
                      {p.zones_visited?.length > 0 && ` · zones: ${p.zones_visited.join(' → ')}`}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>Person Movement Timeline {timeline ? `· ${timeline.person.person_label}` : ''}</h3>
          {!timeline ? (
            <div className="empty">Select a tracked person to view entry, movement, visibility intervals, and exit timestamps.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 360, overflowY: 'auto' }}>
              {timeline.timeline_events.map((ev, idx) => (
                <div key={idx} className="tl-row">
                  <div style={{ flex: 1 }}>
                    <span className="badge">{ev.kind}</span>
                    {ev.kind === 'activity' && (
                      <span className="badge" style={{ marginLeft: 6 }}>
                        {String(ev.activity || 'unknown').toUpperCase()} · {Math.round((ev.confidence || 0) * 100)}%
                      </span>
                    )}
                    <div style={{ fontSize: 13, marginTop: 4 }}>{ev.summary}</div>
                  </div>
                  {ev.video_offset_s != null && timeline.recording && (
                    <button
                      className="chip"
                      onClick={() => jumpToOffset(ev.video_offset_s, timeline.recording.recording_id)}
                    >
                      Jump @ {ev.video_offset_s}s
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Imported Video Observations summary */}
      {isSelectedImported && observationListTotal > 0 && (
        <div className="card" style={{ marginTop: 16 }}>
          <h3>Imported Video Object Observations ({observationList.length} of {observationListTotal})</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 260, overflowY: 'auto' }}>
            {observationList.map((obs) => (
              <div key={obs.observation_id} className="tl-row">
                <div style={{ flex: 1, fontSize: 13 }}>
                  <span className="badge">{fmtCaptureTime(obs.ts, selectedRec)}</span>
                  {(obs.objects || []).map((o) => `${o.label || o.object_class} (${o.confidence})`).join(', ')}
                </div>
                {obs.video_offset_s != null && (
                  <button
                    className="chip"
                    onClick={() => jumpToOffset(obs.video_offset_s, selectedRec.recording_id, 'imported')}
                  >
                    Jump @ {Number(obs.video_offset_s).toFixed(1)}s
                  </button>
                )}
              </div>
            ))}
          </div>
          {observationListNextOffset != null && (
            <button
              className="chip"
              onClick={() => loadObservationPage(selectedRec.recording_id, observationListNextOffset, true)}
              disabled={observationListLoading}
              style={{ marginTop: 8 }}
            >
              {observationListLoading ? 'Loading…' : `Load more (${observationListTotal - observationList.length} remaining)`}
            </button>
          )}
        </div>
      )}

      <div className="card" style={{ marginTop: 16 }}>
        <h3>Object Interactions (Conservative · Unverified)</h3>
        <p className="muted" style={{ fontSize: 12, marginBottom: 10 }}>
          Co-locations supported by multi-frame visual proximity/overlap. Proximity alone never implies pickup, carrying, or placement.
        </p>
        {interactions.length === 0 ? (
          <div className="empty">No sustained person-object co-locations recorded.</div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {interactions.map((inter) => (
              <div key={inter.interaction_id} className="tl-row">
                <div style={{ flex: 1 }}>
                  <div>
                    <strong>{inter.person_label}</strong> ↔ <strong>{inter.object_class}</strong>{' '}
                    <span className="badge">{inter.relation_label}</span>
                    <span className="badge" style={{ color: 'var(--warn)' }}>{inter.verification_status}</span>
                  </div>
                  <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                    {inter.evidence_note}
                  </div>
                </div>
                {inter.video_offset_s != null && inter.recording_id && (
                  <button
                    className="chip"
                    onClick={() => jumpToOffset(inter.video_offset_s, inter.recording_id)}
                  >
                    Inspect @ {inter.video_offset_s}s
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
