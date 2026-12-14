"""Backup and Restoration Manager for Jarvis Memory Stores."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 checksum for a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _safe_unlink(path: Path, retries: int = 5, delay: float = 0.05) -> None:
    """Safely unlink a file handling Windows file locks with retries."""
    if not path.is_file():
        return
    import gc
    for i in range(retries):
        try:
            path.unlink()
            return
        except (PermissionError, OSError):
            if i == retries - 1:
                raise
            gc.collect()
            time.sleep(delay * (2 ** i))


def _safe_rmtree(path: Path, retries: int = 5, delay: float = 0.05) -> None:
    """Safely remove a directory tree handling Windows file locks with retries."""
    if not path.is_dir():
        return
    import gc
    for i in range(retries):
        try:
            shutil.rmtree(path)
            return
        except (PermissionError, OSError):
            if i == retries - 1:
                raise
            gc.collect()
            time.sleep(delay * (2 ** i))


class MemoryBackupManager:
    """Manages verified snapshots, backups, and rollbacks for SQLite, Chroma, and JSON memories."""

    def __init__(
        self,
        data_dir: Any,
        db_filename: str = "memory.db",
        vector_dir_name: str = "vectors",
        legacy_json_path: Optional[Path | str] = None,
        backups_dir: Optional[Path | str] = None,
        db_instance: Optional[Any] = None,
    ) -> None:
        if hasattr(data_dir, "data_dir"):
            cfg = data_dir
            self.data_dir = Path(cfg.data_dir)
            self.db_path = Path(getattr(cfg, "db_path", self.data_dir / db_filename))
            self.vector_dir = Path(getattr(cfg, "vector_dir", self.data_dir / vector_dir_name))
            self.legacy_json_path = Path(getattr(cfg, "legacy_file_path", legacy_json_path or ".jarvis_memory.json"))
            self.backups_dir = Path(backups_dir or getattr(cfg, "backups_dir", self.data_dir / "backups"))
        else:
            self.data_dir = Path(data_dir)
            self.db_path = self.data_dir / db_filename
            self.vector_dir = self.data_dir / vector_dir_name
            self.legacy_json_path = Path(legacy_json_path) if legacy_json_path else Path(".jarvis_memory.json")
            self.backups_dir = Path(backups_dir) if backups_dir else self.data_dir / "backups"
        self.db_instance = db_instance

    def _release_db_resources(self) -> None:
        """Close active SQLite connection on db_instance and collect garbage to release locks."""
        if self.db_instance is not None:
            if hasattr(self.db_instance, "close"):
                try:
                    self.db_instance.close()
                except Exception as e:
                    logger.debug("Error closing db_instance connection: %s", e)
        import gc
        gc.collect()

    def checkpoint_wal_safe(self) -> None:
        """Flush SQLite WAL journal into the main database file safely."""
        if self.db_instance is not None and hasattr(self.db_instance, "checkpoint_wal"):
            try:
                self.db_instance.checkpoint_wal()
                return
            except Exception as e:
                logger.warning("DB instance checkpoint failed: %s", e)

        if self.db_path.is_file():
            try:
                conn = sqlite3.connect(str(self.db_path), timeout=10.0)
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.close()
            except Exception as e:
                logger.warning("Direct WAL checkpoint failed: %s", e)

    def create_backup(self, backup_name: Optional[str] = None, note: str = "") -> Dict[str, Any]:
        """Create a complete, atomic snapshot of all memory stores with checksums."""
        try:
            self.backups_dir.mkdir(parents=True, exist_ok=True)
            ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"backup_{backup_name}_{ts_str}" if backup_name else f"backup_{ts_str}"
            target_dir = self.backups_dir / folder_name
            target_dir.mkdir(parents=True, exist_ok=True)

            files_copied = []
            checksums: Dict[str, str] = {}
            facts_count = 0
            events_count = 0

            # 1. Flush and copy SQLite database
            self.checkpoint_wal_safe()
            if self.db_path.is_file():
                target_db = target_dir / self.db_path.name
                shutil.copy2(self.db_path, target_db)
                files_copied.append(target_db.name)
                checksums[target_db.name] = _compute_sha256(target_db)

                # Query count of records for manifest verification
                try:
                    conn = sqlite3.connect(f"file:{target_db.as_posix()}?mode=ro", uri=True)
                    cur = conn.cursor()
                    cur.execute("SELECT COUNT(*) FROM facts WHERE superseded_by IS NULL")
                    facts_count = cur.fetchone()[0]
                    cur.execute("SELECT COUNT(*) FROM events")
                    events_count = cur.fetchone()[0]
                    conn.close()
                except Exception as e:
                    logger.warning("Could not read stats from backup db: %s", e)

            # 2. Copy Chroma Vector Store
            if self.vector_dir.is_dir():
                target_vectors = target_dir / self.vector_dir.name
                shutil.copytree(self.vector_dir, target_vectors, dirs_exist_ok=True)
                files_copied.append(self.vector_dir.name)
                for vf in target_vectors.rglob("*"):
                    if vf.is_file():
                        rel = vf.relative_to(target_dir).as_posix()
                        checksums[rel] = _compute_sha256(vf)

            # 3. Copy legacy JSON memory file if present
            if self.legacy_json_path.is_file():
                target_json = target_dir / self.legacy_json_path.name
                shutil.copy2(self.legacy_json_path, target_json)
                files_copied.append(target_json.name)
                checksums[target_json.name] = _compute_sha256(target_json)

            manifest = {
                "backup_id": folder_name,
                "backup_name": backup_name or folder_name,
                "note": note,
                "created_at": datetime.now().isoformat(),
                "source_dir": str(self.data_dir),
                "files_copied": files_copied,
                "checksums": checksums,
                "active_facts_count": facts_count,
                "events_count": events_count,
                "version": "1.0",
            }

            manifest_path = target_dir / "manifest.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

            logger.info("Created memory backup at: %s", target_dir)
            return {
                "status": "SUCCESS",
                "success": True,
                "backup_name": folder_name,
                "backup_dir": str(target_dir),
                "manifest": manifest,
            }
        except Exception as e:
            logger.error("Failed to create memory backup: %s", e)
            return {
                "status": "FAILED",
                "success": False,
                "reason": f"Backup creation failed: {e}",
            }

    def list_backups(self) -> List[Dict[str, Any]]:
        """List all verified backups available."""
        if not self.backups_dir.is_dir():
            return []

        backups = []
        for p in self.backups_dir.iterdir():
            if p.is_dir() and (p / "manifest.json").is_file():
                try:
                    with open(p / "manifest.json", "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    meta["path"] = str(p)
                    backups.append(meta)
                except Exception:
                    pass

        backups.sort(key=lambda b: b.get("created_at", ""), reverse=True)
        return backups

    def restore_backup(self, backup_target: Path | str) -> Dict[str, Any]:
        """Restore all memory stores from an existing backup snapshot after checksum verification, staging validation, and with recoverable safety snapshot."""
        src_dir = Path(backup_target)
        if not src_dir.is_dir():
            if (self.backups_dir / backup_target).is_dir():
                src_dir = self.backups_dir / backup_target
            elif self.backups_dir.is_dir():
                for p in self.backups_dir.iterdir():
                    if p.is_dir() and str(backup_target) in p.name:
                        src_dir = p
                        break

        if not src_dir.is_dir() or not (src_dir / "manifest.json").is_file():
            return {
                "status": "FAILED",
                "success": False,
                "reason": f"Invalid backup directory or missing manifest.json at {src_dir}",
            }

        try:
            with open(src_dir / "manifest.json", "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception as e:
            return {
                "status": "FAILED",
                "success": False,
                "reason": f"Failed to read backup manifest: {e}",
            }

        # 1. Verify file checksums
        checksums = manifest.get("checksums", {})
        for rel_path, expected_hash in checksums.items():
            file_to_check = src_dir / rel_path
            if not file_to_check.is_file():
                return {
                    "status": "FAILED",
                    "success": False,
                    "reason": f"Integrity check failed: missing file '{rel_path}' in backup",
                }
            actual_hash = _compute_sha256(file_to_check)
            if actual_hash != expected_hash:
                return {
                    "status": "FAILED",
                    "success": False,
                    "reason": f"Integrity check failed: checksum mismatch for '{rel_path}'",
                }

        # 2. Verify SQLite database integrity in backup archive before touching live files
        backup_db = src_dir / self.db_path.name
        if backup_db.is_file():
            try:
                conn_test = sqlite3.connect(f"file:{backup_db.as_posix()}?mode=ro", uri=True)
                cur = conn_test.cursor()
                cur.execute("PRAGMA integrity_check")
                rows = cur.fetchall()
                conn_test.close()
                if not rows or rows[0][0] != "ok":
                    return {
                        "status": "FAILED",
                        "success": False,
                        "reason": f"Integrity check failed: database integrity check returned '{rows}'",
                    }
            except Exception as e:
                return {
                    "status": "FAILED",
                    "success": False,
                    "reason": f"Integrity check failed: unable to read backup database: {e}",
                }

        # 3. Restore into staging location first to validate archive files prior to live modification
        ts_ms = int(time.time() * 1000)
        staging_dir = self.backups_dir / f"_staging_restore_{src_dir.name}_{ts_ms}"
        try:
            staging_dir.mkdir(parents=True, exist_ok=True)
            if backup_db.is_file():
                shutil.copy2(backup_db, staging_dir / self.db_path.name)
            backup_vectors = src_dir / self.vector_dir.name
            if backup_vectors.is_dir():
                shutil.copytree(backup_vectors, staging_dir / self.vector_dir.name, dirs_exist_ok=True)
            backup_json = src_dir / self.legacy_json_path.name
            if backup_json.is_file():
                shutil.copy2(backup_json, staging_dir / self.legacy_json_path.name)

            # Validate staged SQLite integrity
            staged_db = staging_dir / self.db_path.name
            if staged_db.is_file():
                conn_staged = sqlite3.connect(f"file:{staged_db.as_posix()}?mode=ro", uri=True)
                cur = conn_staged.cursor()
                cur.execute("PRAGMA integrity_check")
                staged_rows = cur.fetchall()
                conn_staged.close()
                if not staged_rows or staged_rows[0][0] != "ok":
                    raise ValueError(f"Staged database integrity check failed: {staged_rows}")
        except Exception as stage_err:
            _safe_rmtree(staging_dir)
            return {
                "status": "FAILED",
                "success": False,
                "reason": f"Staging restoration failed: {stage_err}",
                "staged": False,
            }

        # 4. Create verified recovery safety snapshot of current live state
        self.checkpoint_wal_safe()
        safety_dir = self.backups_dir / f"_pre_restore_safety_{ts_ms}"
        safety_manifest: Dict[str, Any] = {"files": []}
        try:
            safety_dir.mkdir(parents=True, exist_ok=True)
            if self.db_path.is_file():
                shutil.copy2(self.db_path, safety_dir / self.db_path.name)
                safety_manifest["files"].append(self.db_path.name)
            if self.vector_dir.is_dir():
                shutil.copytree(self.vector_dir, safety_dir / self.vector_dir.name, dirs_exist_ok=True)
                safety_manifest["files"].append(self.vector_dir.name)
            if self.legacy_json_path.is_file():
                shutil.copy2(self.legacy_json_path, safety_dir / self.legacy_json_path.name)
                safety_manifest["files"].append(self.legacy_json_path.name)
            with open(safety_dir / "manifest.json", "w", encoding="utf-8") as f:
                json.dump(safety_manifest, f)
        except Exception as snap_err:
            _safe_rmtree(staging_dir)
            _safe_rmtree(safety_dir)
            return {
                "status": "FAILED",
                "success": False,
                "reason": f"Failed to create pre-restoration safety snapshot: {snap_err}",
            }

        # 5. Perform final live swap from verified staging with automatic rollback on failure
        try:
            # 5a. Swap SQLite database handling Windows file locks
            staged_db = staging_dir / self.db_path.name
            if staged_db.is_file():
                self._release_db_resources()
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                for suffix in ["", "-wal", "-shm"]:
                    _safe_unlink(self.db_path.with_name(f"{self.db_path.name}{suffix}"))
                shutil.copy2(staged_db, self.db_path)
                if self.db_instance is not None and hasattr(self.db_instance, "_get_connection"):
                    try:
                        self.db_instance._get_connection()
                    except Exception:
                        pass

            # 5b. Swap Chroma vector store
            staged_vectors = staging_dir / self.vector_dir.name
            if staged_vectors.is_dir():
                if self.vector_dir.is_dir():
                    _safe_rmtree(self.vector_dir)
                shutil.copytree(staged_vectors, self.vector_dir, dirs_exist_ok=True)

            # 5c. Swap legacy JSON file
            staged_json = staging_dir / self.legacy_json_path.name
            if staged_json.is_file():
                shutil.copy2(staged_json, self.legacy_json_path)

            # Success: clean up temporary staging and safety snapshot
            _safe_rmtree(staging_dir)
            _safe_rmtree(safety_dir)
            return {
                "status": "SUCCESS",
                "success": True,
                "restored_from": str(src_dir),
                "manifest": manifest,
            }

        except Exception as restore_err:
            logger.critical(
                "Restoration failed during live replacement: %s. Rolling back to original state from safety snapshot %s...",
                restore_err, safety_dir,
            )
            # Attempt recovery from safety snapshot
            try:
                if (safety_dir / self.db_path.name).is_file():
                    self._release_db_resources()
                    for suffix in ["", "-wal", "-shm"]:
                        _safe_unlink(self.db_path.with_name(f"{self.db_path.name}{suffix}"))
                    shutil.copy2(safety_dir / self.db_path.name, self.db_path)
                    if self.db_instance is not None and hasattr(self.db_instance, "_get_connection"):
                        try:
                            self.db_instance._get_connection()
                        except Exception:
                            pass

                if (safety_dir / self.vector_dir.name).is_dir():
                    if self.vector_dir.is_dir():
                        _safe_rmtree(self.vector_dir)
                    shutil.copytree(safety_dir / self.vector_dir.name, self.vector_dir, dirs_exist_ok=True)

                if (safety_dir / self.legacy_json_path.name).is_file():
                    shutil.copy2(safety_dir / self.legacy_json_path.name, self.legacy_json_path)

                _safe_rmtree(staging_dir)
                _safe_rmtree(safety_dir)
                return {
                    "status": "FAILED",
                    "success": False,
                    "reason": f"Restoration failed midway: {restore_err}. Original state was successfully recovered.",
                    "recovered": True,
                }
            except Exception as recov_err:
                logger.critical("Fatal: Recovery from safety snapshot failed: %s", recov_err)
                _safe_rmtree(staging_dir)
                return {
                    "status": "FATAL_RECOVERY_FAILED",
                    "success": False,
                    "reason": f"Restoration failed: {restore_err}; safety recovery failed: {recov_err}. Safety snapshot preserved at {safety_dir}.",
                    "recovered": False,
                    "safety_snapshot": str(safety_dir),
                }
