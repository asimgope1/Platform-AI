# Phase 13 — Dynamic IVR Rollback Runbook

## Instant Rollback
1. List versions: `GET /api/v1/ivr/config/versions` (`knowledge:read`)
2. Roll back to previous known-good version (e.g. `v1-baseline`):
   `POST /api/v1/ivr/config/rollback/v1-baseline` (`knowledge:publish`)
3. New calls immediately receive `v1-baseline`; active calls continue uninterrupted on their current snapshot.
