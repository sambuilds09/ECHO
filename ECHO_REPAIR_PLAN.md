# ECHO Repair Plan

## P0 - Startup and integrity

1. Restore test dependencies and establish one repeatable backend test command.
2. Verify route registration and OpenAPI schema.
3. Audit authentication boundaries and add protection where mutating APIs can alter stored data.
4. Confirm migration safety and database/schema consistency.
5. Verify frontend API paths and proxy behavior.

## P1 - Detection, tracking and import

1. Verify YOLO model loading and real detector output with synthetic and real media.
2. Confirm all detections survive filtering and ByteTrack, and fix duplicate or lost-track edge cases.
3. Correct historical EOF timestamps and processing summaries.
4. Add explicit zero-detection/low-evidence completed states instead of successful extraction claims.
5. Return detections, tracks, observations, evidence and processing duration in the import summary.
6. Validate reprocessing, cancellation and deletion data isolation.

## P2 - Person and memory/search

1. Validate person lifecycle timestamps and session isolation.
2. Add recording_id filtering to replay and search surfaces where required.
3. Verify observation and evidence URLs correspond to the right recording/offset.
4. Strengthen baseline movement/disappearance evidence thresholds.
5. Validate protection alert confirmation and acknowledgement persistence.

## P3 - Graph, replay, media and simulation

1. Rebuild graph only from stored evidence and prevent stale duplicates.
2. Verify timeline chronology and frame synchronization.
3. Audit bulk deletion for original recordings and unrelated evidence.
4. Ensure what-if responses remain explicitly simulated and database-read-only.

## P4 - UX and security

1. Surface upload, processing, analysis summary and error states in the React UI.
2. Remove misleading success presentation for completed jobs with no detections.
3. Sanitize file and camera metadata and preserve auth-key usage on mutating calls.
4. Add frontend loading/empty/error handling tests where practical.

