"""Autonomous File Handling Agent for Jarvis AI."""

from __future__ import annotations

import fnmatch
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from jarvis.agents.file.models import (
    FileInfo,
    FileMetadata,
    FileOperation,
    FileResult,
)
from jarvis.agents.file.reader import SafeFileReader
from jarvis.agents.file.security import FileSecurityPolicy

logger = logging.getLogger(__name__)


class FileAgent:
    """
    Autonomous File Handling Agent for Jarvis.
    
    Responsibilities:
    - Confinement: operations are strictly bound within authorized roots.
    - Path traversal and unauthorized symlink defense across shallow and recursive operations.
    - Listing, searching, reading, writing, creating, copying, moving, and renaming files.
    - Safe text and PDF extraction with exact UTF-8 byte bounding.
    - Overwrite confirmation enforcement on destructive operations (distinguishing files vs directories).
    - Structured result reporting for Brain/TaskManager consumption.
    - Cooperative cancellation and side-effect checkpointing.
    - Atomic filesystem modifications (using temp-file + atomic replace) to prevent partial writes.
    """

    MAX_TRAVERSAL_NODES = 25_000

    def __init__(
        self,
        security_policy: Optional[FileSecurityPolicy] = None,
        allowed_roots: Optional[Sequence[Union[str, Path]]] = None,
    ):
        self.security = security_policy or FileSecurityPolicy(allowed_roots=allowed_roots)

    # ============================================================
    # Public File Operations
    # ============================================================

    def list_dir(
        self,
        path: Union[str, Path] = ".",
        recursive: bool = False,
        max_items: int = 500,
        cancel_event: Optional[threading.Event] = None,
    ) -> FileResult:
        """List files and directories within an authorized directory."""
        try:
            if not isinstance(max_items, int) or max_items <= 0:
                raise ValueError(f"max_items must be a positive integer, got {max_items}.")
            max_items = min(max_items, 10_000)

            target = self.security.validate_path(path, must_exist=True)
            if not target.is_dir():
                return FileResult(
                    success=False,
                    operation=FileOperation.LIST,
                    error=f"Path '{target.name}' is not a directory.",
                    message=f"Path '{target.name}' is not a directory.",
                )

            items: List[FileInfo] = []
            truncated = False
            nodes_visited = 0

            if recursive:
                for root, dirs, files in os.walk(target, followlinks=False):
                    if cancel_event and cancel_event.is_set():
                        raise RuntimeError("Operation cancelled by user.")

                    rel_root = Path(root)

                    # Inspect and validate directories
                    for d in list(dirs):
                        nodes_visited += 1
                        if len(items) >= max_items or nodes_visited >= self.MAX_TRAVERSAL_NODES:
                            truncated = True
                            break
                        p = rel_root / d
                        # Do not traverse into unauthorized symlink directories
                        if os.path.islink(p) and not self._is_safe_symlink(p):
                            dirs.remove(d)
                            continue
                        items.append(self._build_file_info(p, is_dir=True))

                    if truncated:
                        break

                    # Inspect files
                    for f in files:
                        nodes_visited += 1
                        if len(items) >= max_items or nodes_visited >= self.MAX_TRAVERSAL_NODES:
                            truncated = True
                            break
                        p = rel_root / f
                        if os.path.islink(p) and not self._is_safe_symlink(p):
                            continue
                        items.append(self._build_file_info(p, is_dir=False))

                    if truncated:
                        break
            else:
                for entry in target.iterdir():
                    if cancel_event and cancel_event.is_set():
                        raise RuntimeError("Operation cancelled by user.")
                    if len(items) >= max_items:
                        truncated = True
                        break
                    if os.path.islink(entry) and not self._is_safe_symlink(entry):
                        continue
                    items.append(self._build_file_info(entry, is_dir=entry.is_dir()))

            items.sort(key=lambda x: (not x.is_dir, x.name.lower()))
            return FileResult(
                success=True,
                operation=FileOperation.LIST,
                message=f"Successfully listed {len(items)} items in '{target.name}'.",
                data=items,
                truncated=truncated,
                metadata={"target": str(target), "count": len(items)},
            )
        except Exception as e:
            return self._handle_error(FileOperation.LIST, e)

    def search_files(
        self,
        pattern: str = "*",
        root_path: Union[str, Path] = ".",
        extension: Optional[str] = None,
        min_size: Optional[int] = None,
        max_size: Optional[int] = None,
        max_results: int = 200,
        cancel_event: Optional[threading.Event] = None,
    ) -> FileResult:
        """Search for files matching name patterns, extensions, and size constraints."""
        try:
            if not isinstance(max_results, int) or max_results <= 0:
                raise ValueError(f"max_results must be a positive integer, got {max_results}.")
            max_results = min(max_results, 5_000)

            if min_size is not None and (not isinstance(min_size, int) or min_size < 0):
                raise ValueError(f"min_size must be a non-negative integer, got {min_size}.")
            if max_size is not None and (not isinstance(max_size, int) or max_size < 0):
                raise ValueError(f"max_size must be a non-negative integer, got {max_size}.")
            if min_size is not None and max_size is not None and min_size > max_size:
                raise ValueError(f"min_size ({min_size}) cannot be greater than max_size ({max_size}).")

            target_root = self.security.validate_path(root_path, must_exist=True)
            if not target_root.is_dir():
                return FileResult(
                    success=False,
                    operation=FileOperation.SEARCH,
                    error=f"Search root '{target_root.name}' is not a directory.",
                )

            matches: List[FileInfo] = []
            truncated = False
            nodes_visited = 0
            norm_ext = extension.lower().strip() if extension else None
            if norm_ext and not norm_ext.startswith("."):
                norm_ext = f".{norm_ext}"

            for root, dirs, files in os.walk(target_root, followlinks=False):
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("Operation cancelled by user.")

                # Filter out unauthorized symlink directories to avoid traversing them
                for d in list(dirs):
                    nodes_visited += 1
                    p = Path(root) / d
                    if os.path.islink(p) and not self._is_safe_symlink(p):
                        dirs.remove(d)

                for filename in files:
                    nodes_visited += 1
                    if len(matches) >= max_results or nodes_visited >= self.MAX_TRAVERSAL_NODES:
                        truncated = True
                        break

                    # Match pattern
                    if pattern and not fnmatch.fnmatch(filename.lower(), pattern.lower()):
                        continue

                    # Match extension
                    file_ext = os.path.splitext(filename)[1].lower()
                    if norm_ext and file_ext != norm_ext:
                        continue

                    file_path = Path(root) / filename
                    if os.path.islink(file_path) and not self._is_safe_symlink(file_path):
                        continue
                    try:
                        sz = file_path.stat().st_size
                    except OSError:
                        sz = 0

                    # Match size limits
                    if min_size is not None and sz < min_size:
                        continue
                    if max_size is not None and sz > max_size:
                        continue

                    matches.append(self._build_file_info(file_path, is_dir=False))

                if truncated:
                    break

            return FileResult(
                success=True,
                operation=FileOperation.SEARCH,
                message=f"Found {len(matches)} files matching criteria.",
                data=matches,
                truncated=truncated,
                metadata={
                    "pattern": pattern,
                    "extension": extension,
                    "count": len(matches),
                    "search_root": str(target_root),
                },
            )
        except Exception as e:
            return self._handle_error(FileOperation.SEARCH, e)

    def read_file(
        self,
        path: Union[str, Path],
        max_bytes: Optional[int] = None,
        max_lines: Optional[int] = None,
        max_pdf_pages: Optional[int] = None,
    ) -> FileResult:
        """Read a text file or extract text from a PDF document safely."""
        try:
            target = self.security.validate_path(path, must_exist=True)
            if target.is_dir():
                return FileResult(
                    success=False,
                    operation=FileOperation.READ,
                    error=f"Cannot read directory '{target.name}'.",
                )

            ext = target.suffix.lower()
            if ext == ".pdf":
                text, truncated, total_pages, pages_read = SafeFileReader.extract_pdf_text(
                    target, max_pages=max_pdf_pages, max_bytes=max_bytes
                )
                return FileResult(
                    success=True,
                    operation=FileOperation.READ,
                    message=f"Successfully extracted text from PDF '{target.name}' ({pages_read}/{total_pages} pages).",
                    data=text,
                    truncated=truncated,
                    metadata={
                        "path": str(target),
                        "is_pdf": True,
                        "total_pages": total_pages,
                        "pages_read": pages_read,
                        "size_bytes": target.stat().st_size,
                    },
                )
            else:
                text, truncated, bytes_read = SafeFileReader.read_text_file(
                    target, max_bytes=max_bytes, max_lines=max_lines
                )
                return FileResult(
                    success=True,
                    operation=FileOperation.READ,
                    message=f"Successfully read file '{target.name}' ({bytes_read} bytes read).",
                    data=text,
                    truncated=truncated,
                    metadata={
                        "path": str(target),
                        "is_pdf": False,
                        "bytes_read": bytes_read,
                        "size_bytes": target.stat().st_size,
                    },
                )
        except Exception as e:
            return self._handle_error(FileOperation.READ, e)

    def write_file(
        self,
        path: Union[str, Path],
        content: str,
        overwrite: bool = False,
        confirm_overwrite: bool = False,
        append: bool = False,
        encoding: str = "utf-8",
    ) -> FileResult:
        """
        Create or update a text file safely within authorized directories.
        
        Uses atomic staging + replace for overwrites to eliminate partial file writes,
        and exclusive creation ("x") for new files to reduce TOCTOU race conditions.
        """
        try:
            target = self.security.validate_path(path, must_exist=False)
            if target.exists() and target.is_dir():
                raise IsADirectoryError(f"Target '{target.name}' is an existing directory.")

            # Ensure parent directories exist
            target.parent.mkdir(parents=True, exist_ok=True)

            if append:
                # Append to existing or new file
                with open(target, "a", encoding=encoding, errors="replace", newline="") as f:
                    f.write(content)
                action = "Appended to"
            else:
                if not (overwrite or confirm_overwrite):
                    # Use exclusive creation mode 'x' to atomically prevent overwrite race conditions
                    try:
                        with open(target, "x", encoding=encoding, errors="replace", newline="") as f:
                            f.write(content)
                        action = "Wrote"
                    except FileExistsError:
                        self.security.check_overwrite_allowed(
                            target, overwrite=overwrite, confirm_overwrite=confirm_overwrite
                        )
                        raise
                else:
                    # Write to temporary file in the same directory and replace atomically
                    temp_name = f".tmp_write_{uuid.uuid4().hex}_{target.name}"
                    temp_path = target.parent / temp_name
                    try:
                        with open(temp_path, "w", encoding=encoding, errors="replace", newline="") as f:
                            f.write(content)
                        # Atomic replace on POSIX and Windows (Python 3.3+)
                        os.replace(str(temp_path), str(target))
                        action = "Wrote (overwriting)"
                    finally:
                        if temp_path.exists():
                            try:
                                temp_path.unlink()
                            except OSError:
                                pass

            # Verify filesystem effect
            if not target.exists():
                raise IOError(f"Verification failed: file '{target.name}' was not created.")

            written_bytes = target.stat().st_size
            return FileResult(
                success=True,
                operation=FileOperation.WRITE,
                message=f"{action} file '{target.name}' ({written_bytes} bytes total).",
                data=str(target),
                metadata={"path": str(target), "size_bytes": written_bytes},
            )
        except Exception as e:
            return self._handle_error(FileOperation.WRITE, e)

    def create_dir(
        self,
        path: Union[str, Path],
        parents: bool = True,
        exist_ok: bool = True,
    ) -> FileResult:
        """Create a new folder safely within authorized directories."""
        try:
            target = self.security.validate_path(path, must_exist=False)
            target.mkdir(parents=parents, exist_ok=exist_ok)
            return FileResult(
                success=True,
                operation=FileOperation.CREATE_DIR,
                message=f"Created folder '{target.name}'.",
                data=str(target),
                metadata={"path": str(target)},
            )
        except Exception as e:
            return self._handle_error(FileOperation.CREATE_DIR, e)

    def copy_file(
        self,
        src: Union[str, Path],
        dst: Union[str, Path],
        overwrite: bool = False,
        confirm_overwrite: bool = False,
        confirm_dir_overwrite: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> FileResult:
        """
        Copy a file or directory safely to an authorized destination.
        
        Enforces recursive symbolic link inspection, overwrite controls, and rollback on failure.
        """
        try:
            source = self.security.validate_path(src, must_exist=True)
            destination = self.security.validate_path(dst, must_exist=False)

            if destination.is_dir() and source.is_file():
                destination = destination / source.name

            if source.is_dir():
                self._secure_copy_dir(
                    source=source,
                    destination=destination,
                    overwrite=overwrite,
                    confirm_overwrite=confirm_overwrite,
                    confirm_dir_overwrite=confirm_dir_overwrite,
                    cancel_event=cancel_event,
                )
            else:
                if destination.exists():
                    self.security.check_overwrite_allowed(
                        destination,
                        overwrite=overwrite,
                        confirm_overwrite=confirm_overwrite,
                        confirm_dir_overwrite=confirm_dir_overwrite,
                    )

                destination.parent.mkdir(parents=True, exist_ok=True)
                # Copy file safely via temporary file to prevent partial destinations
                temp_dst = destination.parent / f".tmp_cp_{uuid.uuid4().hex}_{destination.name}"
                try:
                    shutil.copy2(source, temp_dst)
                    os.replace(str(temp_dst), str(destination))
                finally:
                    if temp_dst.exists():
                        try:
                            temp_dst.unlink()
                        except OSError:
                            pass

            if not destination.exists():
                raise IOError(f"Copy verification failed: destination '{destination.name}' does not exist.")

            return FileResult(
                success=True,
                operation=FileOperation.COPY,
                message=f"Copied '{source.name}' to '{destination.name}'.",
                data=str(destination),
                metadata={"src": str(source), "dst": str(destination)},
            )
        except Exception as e:
            return self._handle_error(FileOperation.COPY, e)

    def move_file(
        self,
        src: Union[str, Path],
        dst: Union[str, Path],
        overwrite: bool = False,
        confirm_overwrite: bool = False,
        confirm_dir_overwrite: bool = False,
    ) -> FileResult:
        """Move a file or directory safely to an authorized destination."""
        try:
            source = self.security.validate_path(src, must_exist=True)
            destination = self.security.validate_path(dst, must_exist=False)

            if destination.is_dir() and source.is_file():
                destination = destination / source.name

            if destination.exists():
                self.security.check_overwrite_allowed(
                    destination,
                    overwrite=overwrite,
                    confirm_overwrite=confirm_overwrite,
                    confirm_dir_overwrite=confirm_dir_overwrite,
                )
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()

            destination.parent.mkdir(parents=True, exist_ok=True)

            # If moving directory, pre-validate no unauthorized symlinks inside
            if source.is_dir():
                self._validate_dir_symlinks(source)

            shutil.move(str(source), str(destination))

            if not destination.exists():
                raise IOError(f"Move verification failed: destination '{destination.name}' does not exist.")

            return FileResult(
                success=True,
                operation=FileOperation.MOVE,
                message=f"Moved '{source.name}' to '{destination.name}'.",
                data=str(destination),
                metadata={"src": str(source), "dst": str(destination)},
            )
        except Exception as e:
            return self._handle_error(FileOperation.MOVE, e)

    def rename_file(
        self,
        src: Union[str, Path],
        new_name_or_dst: Union[str, Path],
        overwrite: bool = False,
        confirm_overwrite: bool = False,
        confirm_dir_overwrite: bool = False,
    ) -> FileResult:
        """Rename a file or directory within its folder or move it to a new name."""
        try:
            source = self.security.validate_path(src, must_exist=True)
            new_path_obj = Path(new_name_or_dst)

            if not new_path_obj.is_absolute() and len(new_path_obj.parts) == 1:
                destination = source.parent / new_path_obj.name
            else:
                destination = self.security.validate_path(new_name_or_dst, must_exist=False)

            destination = self.security.validate_path(destination, must_exist=False)

            if destination.exists() and destination != source:
                self.security.check_overwrite_allowed(
                    destination,
                    overwrite=overwrite,
                    confirm_overwrite=confirm_overwrite,
                    confirm_dir_overwrite=confirm_dir_overwrite,
                )
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    # On Windows os.replace replaces files atomically
                    pass

            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(str(source), str(destination))

            if not destination.exists():
                raise IOError(f"Rename verification failed: destination '{destination.name}' does not exist.")

            return FileResult(
                success=True,
                operation=FileOperation.RENAME,
                message=f"Renamed '{source.name}' to '{destination.name}'.",
                data=str(destination),
                metadata={"src": str(source), "dst": str(destination)},
            )
        except Exception as e:
            return self._handle_error(FileOperation.RENAME, e)

    def get_metadata(self, path: Union[str, Path]) -> FileResult:
        """Retrieve detailed metadata for a file or directory."""
        try:
            target = self.security.validate_path(path, must_exist=True)
            st = target.stat()
            is_dir = target.is_dir()
            is_file = target.is_file()
            line_count = None

            if is_file and target.suffix.lower() in {".txt", ".md", ".py", ".json", ".csv", ".log", ".yaml", ".yml"}:
                try:
                    with open(target, "r", encoding="utf-8", errors="replace") as f:
                        line_count = sum(1 for _ in f)
                except Exception:
                    line_count = None

            metadata = FileMetadata(
                name=target.name,
                path=str(target),
                is_dir=is_dir,
                is_file=is_file,
                size_bytes=st.st_size if not is_dir else 0,
                modified_at=st.st_mtime,
                created_at=st.st_ctime,
                extension=target.suffix.lower(),
                is_symlink=target.is_symlink(),
                is_readable=os.access(target, os.R_OK),
                is_writable=os.access(target, os.W_OK),
                line_count=line_count,
                mime_hint=self._guess_mime(target.suffix.lower()),
            )

            return FileResult(
                success=True,
                operation=FileOperation.METADATA,
                message=f"Retrieved metadata for '{target.name}'.",
                data=metadata,
                metadata=metadata.model_dump(),
            )
        except Exception as e:
            return self._handle_error(FileOperation.METADATA, e)

    # ============================================================
    # Unified Execution & Task Integration
    # ============================================================

    def execute(self, operation: Union[FileOperation, str], **kwargs: Any) -> FileResult:
        """Unified dispatch for all file operations with strict operation validation."""
        op_str = operation.value if hasattr(operation, "value") else str(operation)
        try:
            op_enum = FileOperation(op_str.upper())
        except (ValueError, KeyError, AttributeError):
            return FileResult(
                success=False,
                operation=FileOperation.LIST,
                error=f"Unsupported file operation: '{op_str}'. Supported operations: {[o.value for o in FileOperation]}",
                message=f"Unsupported file operation: '{op_str}'",
                metadata={"status": "INVALID_OPERATION"},
            )

        dispatch = {
            FileOperation.LIST: self.list_dir,
            FileOperation.SEARCH: self.search_files,
            FileOperation.READ: self.read_file,
            FileOperation.WRITE: self.write_file,
            FileOperation.CREATE_DIR: self.create_dir,
            FileOperation.COPY: self.copy_file,
            FileOperation.MOVE: self.move_file,
            FileOperation.RENAME: self.rename_file,
            FileOperation.METADATA: self.get_metadata,
        }

        handler = dispatch.get(op_enum)
        if not handler:
            return FileResult(
                success=False,
                operation=op_enum,
                error=f"Unsupported file operation: {op_enum}",
                metadata={"status": "INVALID_OPERATION"},
            )

        return handler(**kwargs)

    def handle_task(self, task_request: Any) -> FileResult:
        """
        Handle a TaskRequest from TaskManager or Supervisor.
        
        Validates operations against FileOperation, enforces required argument validation,
        respects cooperative cancellation, records side-effects, and returns FileResult.
        """
        context = getattr(task_request, "context", {}) or {}
        cancel_event = context.get("cancel_event")
        task_manager = context.get("task_manager")
        task_id = getattr(task_request, "task_id", None) or context.get("task_id")

        if cancel_event and cancel_event.is_set():
            return FileResult(
                success=False,
                operation=FileOperation.LIST,
                error="Task cancelled by user.",
                message="Task cancelled by user.",
                metadata={"status": "CANCELLED"},
            )

        # Check for structured operation in context
        op_name = context.get("operation")
        if not op_name:
            # Deterministic natural language fallback parsing
            op_name, parsed_params = self._parse_prompt(
                getattr(task_request, "task_description", "") or getattr(task_request, "user_input", "")
            )
            context = {**context, **parsed_params}

        if not op_name:
            return FileResult(
                success=False,
                operation=FileOperation.LIST,
                error=(
                    "Missing operation: No valid filesystem operation specified in task request. "
                    f"Supported operations: {[o.value for o in FileOperation]}."
                ),
                message="Missing operation",
                metadata={"status": "MISSING_OPERATION"},
            )

        # Validate operation name strictly — do not silently fallback to LIST
        try:
            op_enum = FileOperation(str(op_name).upper())
        except (ValueError, KeyError, AttributeError):
            return FileResult(
                success=False,
                operation=FileOperation.LIST,
                error=f"Invalid or unsupported file operation: '{op_name}'. Supported operations: {[o.value for o in FileOperation]}.",
                message=f"Invalid operation '{op_name}'",
                metadata={"status": "INVALID_OPERATION", "invalid_operation": str(op_name)},
            )

        # Centralized argument extraction and validation
        validated_args, validation_err = self._validate_and_extract_args(op_enum, context)
        if validation_err:
            return FileResult(
                success=False,
                operation=op_enum,
                error=validation_err,
                message=f"Validation error: {validation_err}",
                metadata={"status": "VALIDATION_ERROR"},
            )

        # Check cancellation before dispatching operation
        if cancel_event and cancel_event.is_set():
            return FileResult(
                success=False,
                operation=op_enum,
                error="Task cancelled by user.",
                message="Task cancelled by user.",
                metadata={"status": "CANCELLED"},
            )

        result = self.execute(op_enum, **validated_args)

        # Record external side-effect if modifying operation succeeded
        if result.success and task_manager and task_id and op_enum in {
            FileOperation.WRITE, FileOperation.CREATE_DIR, FileOperation.COPY,
            FileOperation.MOVE, FileOperation.RENAME
        }:
            checkpoint_key = f"{op_enum.value}:{validated_args.get('path') or validated_args.get('dst')}"
            try:
                task_manager.record_side_effect(task_id, checkpoint_key)
            except Exception:
                pass

        return result

    # ============================================================
    # Helpers & Security Primitives
    # ============================================================

    def _secure_copy_dir(
        self,
        source: Path,
        destination: Path,
        overwrite: bool = False,
        confirm_overwrite: bool = False,
        confirm_dir_overwrite: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """
        Recursively copy a directory with pre-traversal symlink checks,
        confinement guarantees, and rollback on error or cancellation.
        """
        if destination.exists():
            self.security.check_overwrite_allowed(
                destination,
                overwrite=overwrite,
                confirm_overwrite=confirm_overwrite,
                confirm_dir_overwrite=confirm_dir_overwrite,
            )

        # Phase 1: Pre-scan source tree for unauthorized symlinks
        self._validate_dir_symlinks(source)

        if destination.exists() and (confirm_dir_overwrite or overwrite):
            shutil.rmtree(destination)

        destination.mkdir(parents=True, exist_ok=True)

        # Phase 2: Copy items while validating each step
        try:
            for root, dirs, files in os.walk(source, followlinks=False):
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("Operation cancelled by user.")

                rel_path = Path(root).relative_to(source)
                target_dir = destination / rel_path
                target_dir.mkdir(parents=True, exist_ok=True)

                for f in files:
                    if cancel_event and cancel_event.is_set():
                        raise RuntimeError("Operation cancelled by user.")

                    s_file = Path(root) / f
                    d_file = target_dir / f

                    if os.path.islink(s_file):
                        # Ensure link points inside allowed roots
                        real_target = self.security.validate_symlink(s_file)
                        # Copy content of the authorized internal file
                        shutil.copy2(real_target, d_file)
                    else:
                        shutil.copy2(s_file, d_file)

        except Exception:
            # Clean up partial destination on failure or cancellation
            if destination.exists():
                try:
                    shutil.rmtree(destination)
                except Exception:
                    pass
            raise

    def _validate_dir_symlinks(self, directory: Path) -> None:
        """Scan all entries in a directory tree to ensure no unauthorized symlinks exist."""
        for root, dirs, files in os.walk(directory, followlinks=False):
            for entry_name in dirs + files:
                entry_path = Path(root) / entry_name
                if os.path.islink(entry_path):
                    self.security.validate_symlink(entry_path)

    def _validate_and_extract_args(
        self, op_enum: FileOperation, context: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Validate required arguments and parameter types for each operation."""
        args: Dict[str, Any] = {}

        if op_enum == FileOperation.LIST:
            # Path can be specified or default to primary allowed root '.'
            path_val = context.get("path") or "."
            args["path"] = path_val
            args["recursive"] = bool(context.get("recursive", False))
            if "max_items" in context:
                try:
                    mi = int(context["max_items"])
                    if mi <= 0:
                        return None, f"max_items must be a positive integer, got {mi}."
                    args["max_items"] = mi
                except (ValueError, TypeError):
                    return None, f"Invalid max_items parameter: {context.get('max_items')}."

        elif op_enum == FileOperation.SEARCH:
            args["pattern"] = str(context.get("pattern", "*"))
            args["root_path"] = context.get("root_path", context.get("path", "."))
            args["extension"] = context.get("extension")
            if "min_size" in context and context["min_size"] is not None:
                try:
                    ms = int(context["min_size"])
                    if ms < 0:
                        return None, f"min_size must be non-negative, got {ms}."
                    args["min_size"] = ms
                except (ValueError, TypeError):
                    return None, f"Invalid min_size parameter: {context.get('min_size')}."
            if "max_size" in context and context["max_size"] is not None:
                try:
                    xs = int(context["max_size"])
                    if xs < 0:
                        return None, f"max_size must be non-negative, got {xs}."
                    args["max_size"] = xs
                except (ValueError, TypeError):
                    return None, f"Invalid max_size parameter: {context.get('max_size')}."
            if "max_results" in context and context["max_results"] is not None:
                try:
                    mr = int(context["max_results"])
                    if mr <= 0:
                        return None, f"max_results must be a positive integer, got {mr}."
                    args["max_results"] = mr
                except (ValueError, TypeError):
                    return None, f"Invalid max_results parameter: {context.get('max_results')}."

        elif op_enum == FileOperation.READ:
            path_val = context.get("path")
            if not path_val or not str(path_val).strip():
                return None, "Missing required parameter 'path' for READ operation."
            args["path"] = path_val
            if "max_bytes" in context and context["max_bytes"] is not None:
                try:
                    mb = int(context["max_bytes"])
                    if mb <= 0:
                        return None, f"max_bytes must be a positive integer, got {mb}."
                    args["max_bytes"] = mb
                except (ValueError, TypeError):
                    return None, f"Invalid max_bytes parameter: {context.get('max_bytes')}."
            if "max_lines" in context and context["max_lines"] is not None:
                try:
                    ml = int(context["max_lines"])
                    if ml <= 0:
                        return None, f"max_lines must be a positive integer, got {ml}."
                    args["max_lines"] = ml
                except (ValueError, TypeError):
                    return None, f"Invalid max_lines parameter: {context.get('max_lines')}."

        elif op_enum == FileOperation.WRITE:
            path_val = context.get("path")
            if not path_val or not str(path_val).strip():
                return None, "Missing required parameter 'path' for WRITE operation."
            if "content" not in context or context["content"] is None:
                return None, "Missing required parameter 'content' for WRITE operation."
            args["path"] = path_val
            args["content"] = str(context["content"])
            args["overwrite"] = bool(context.get("overwrite", False))
            args["confirm_overwrite"] = bool(context.get("confirm_overwrite", False))
            args["append"] = bool(context.get("append", False))

        elif op_enum == FileOperation.CREATE_DIR:
            path_val = context.get("path")
            if not path_val or not str(path_val).strip():
                return None, "Missing required parameter 'path' for CREATE_DIR operation."
            args["path"] = path_val
            args["parents"] = bool(context.get("parents", True))
            args["exist_ok"] = bool(context.get("exist_ok", True))

        elif op_enum in {FileOperation.COPY, FileOperation.MOVE}:
            src_val = context.get("src") or context.get("source")
            dst_val = context.get("dst") or context.get("destination")
            if not src_val or not str(src_val).strip():
                return None, f"Missing required parameter 'src' for {op_enum.value} operation."
            if not dst_val or not str(dst_val).strip():
                return None, f"Missing required parameter 'dst' for {op_enum.value} operation."
            args["src"] = src_val
            args["dst"] = dst_val
            args["overwrite"] = bool(context.get("overwrite", False))
            args["confirm_overwrite"] = bool(context.get("confirm_overwrite", False))
            args["confirm_dir_overwrite"] = bool(context.get("confirm_dir_overwrite", False))

        elif op_enum == FileOperation.RENAME:
            src_val = context.get("src") or context.get("source") or context.get("path")
            new_name_val = context.get("new_name") or context.get("dst")
            if not src_val or not str(src_val).strip():
                return None, "Missing required parameter 'src' for RENAME operation."
            if not new_name_val or not str(new_name_val).strip():
                return None, "Missing required parameter 'new_name' for RENAME operation."
            args["src"] = src_val
            args["new_name_or_dst"] = new_name_val
            args["overwrite"] = bool(context.get("overwrite", False))
            args["confirm_overwrite"] = bool(context.get("confirm_overwrite", False))
            args["confirm_dir_overwrite"] = bool(context.get("confirm_dir_overwrite", False))

        elif op_enum == FileOperation.METADATA:
            path_val = context.get("path")
            if not path_val or not str(path_val).strip():
                return None, "Missing required parameter 'path' for METADATA operation."
            args["path"] = path_val

        return args, None

    def _is_safe_symlink(self, path: Path) -> bool:
        """Return whether a symlink resolves inside an authorized file root."""
        try:
            self.security.validate_symlink(path)
            return True
        except PermissionError:
            return False

    def _build_file_info(self, path: Path, is_dir: bool) -> FileInfo:
        try:
            st = path.stat()
            size = st.st_size if not is_dir else 0
            mtime = st.st_mtime
            ctime = st.st_ctime
            is_sym = path.is_symlink()
        except OSError:
            size, mtime, ctime, is_sym = 0, 0.0, 0.0, False

        return FileInfo(
            name=path.name,
            path=str(path),
            is_dir=is_dir,
            size_bytes=size,
            modified_at=mtime,
            created_at=ctime,
            extension=path.suffix.lower() if not is_dir else "",
            is_symlink=is_sym,
        )

    @classmethod
    def _handle_error(cls, operation: FileOperation, error: Exception) -> FileResult:
        err_msg = FileSecurityPolicy.sanitize_text(str(error))
        logger.error("[FILE_AGENT] Operation %s failed: %s", operation.value, err_msg)
        return FileResult(
            success=False,
            operation=operation,
            error=err_msg,
            message=f"Operation {operation.value} failed: {err_msg}",
        )

    @staticmethod
    def _guess_mime(extension: str) -> str:
        mimes = {
            ".txt": "text/plain",
            ".pdf": "application/pdf",
            ".json": "application/json",
            ".md": "text/markdown",
            ".py": "text/x-python",
            ".csv": "text/csv",
            ".html": "text/html",
            ".yaml": "text/yaml",
            ".yml": "text/yaml",
        }
        return mimes.get(extension.lower(), "application/octet-stream")

    @staticmethod
    def _parse_prompt(prompt: str) -> tuple[str, Dict[str, Any]]:
        """Safe fallback parser for user prompts delegating to File Agent."""
        p = prompt.strip().lower()
        params: Dict[str, Any] = {}
        if not p:
            return "", params

        if any(w in p for w in ["search for", "find file", "find files", "search file"]):
            return "SEARCH", params
        if any(w in p for w in ["read file", "read ", "cat ", "view file", "open file"]):
            return "READ", params
        if any(w in p for w in ["write to", "write file", "create file", "save file"]):
            return "WRITE", params
        if any(w in p for w in ["make dir", "mkdir", "create folder", "create directory"]):
            return "CREATE_DIR", params
        if any(w in p for w in ["copy file", "copy folder", "copy dir"]):
            return "COPY", params
        if any(w in p for w in ["move file", "move folder", "move dir"]):
            return "MOVE", params
        if any(w in p for w in ["rename file", "rename folder", "rename dir"]):
            return "RENAME", params
        if any(w in p for w in ["file metadata", "file info", "file stat", "get metadata"]):
            return "METADATA", params
        if any(w in p for w in ["list files", "list dir", "list directory", "ls "]):
            return "LIST", params

        return "", params
