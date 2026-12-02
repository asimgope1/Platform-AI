# Backup & Restore Runbook

- **PostgreSQL + pgvector Backup:** `pg_dump -Fc "$DATABASE_URL" -f backup_$(date +%F).dump`
- **Uploaded Documents Backup:** `tar -czf uploads_$(date +%F).tar.gz data/knowledge_uploads/`
- **Restore:** `pg_restore -d "$DATABASE_URL" --clean --if-exists backup_YYYY-MM-DD.dump`
- **Knowledge Rollback:** Use `KnowledgeGovernanceService.rollback_version()` to atomically restore a `superseded` version without deleting newer versions.
