"""Data models and schemas for the File Handling Agent."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class FileOperation(str, Enum):
    """Supported file handling operations."""
    LIST = "LIST"
    SEARCH = "SEARCH"
    READ = "READ"
    WRITE = "WRITE"
    CREATE_DIR = "CREATE_DIR"
    COPY = "COPY"
    MOVE = "MOVE"
    RENAME = "RENAME"
    METADATA = "METADATA"


class FileInfo(BaseModel):
    """Basic file or directory descriptor."""
    name: str = Field(description="Name of the file or directory")
    path: str = Field(description="Canonical path (or relative path)")
    is_dir: bool = Field(default=False, description="True if entry is a directory")
    size_bytes: int = Field(default=0, description="Size of file in bytes")
    modified_at: float = Field(default=0.0, description="POSIX timestamp of last modification")
    created_at: float = Field(default=0.0, description="POSIX timestamp of creation")
    extension: str = Field(default="", description="File extension, e.g. .txt, .pdf")
    is_symlink: bool = Field(default=False, description="True if entry is a symbolic link")

    model_config = {"use_enum_values": True}


class FileMetadata(BaseModel):
    """Detailed metadata for a file or directory."""
    name: str
    path: str
    is_dir: bool
    is_file: bool
    size_bytes: int
    modified_at: float
    created_at: float
    extension: str
    is_symlink: bool = False
    is_readable: bool = True
    is_writable: bool = True
    line_count: Optional[int] = None
    mime_hint: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"use_enum_values": True}


class FileResult(BaseModel):
    """
    Structured outcome of a File Handling Agent operation.
    
    Provides deterministic status, structured data payload, error descriptions,
    and a human-readable summary that the Jarvis Brain / Supervisor can explain.
    """
    success: bool = Field(description="Whether the operation succeeded")
    operation: FileOperation = Field(description="The operation that was executed")
    message: str = Field(default="", description="High-level description of the outcome")
    data: Optional[Any] = Field(default=None, description="Structured payload (e.g. text content, list of FileInfo)")
    error: Optional[str] = Field(default=None, description="Error message if operation failed")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Operational metadata and context")
    truncated: bool = Field(default=False, description="True if read data or list was truncated due to limits")

    model_config = {"use_enum_values": True}

    def to_summary_text(self) -> str:
        """Render a concise, human-readable summary of this file operation result."""
        op_name = self.operation.value if hasattr(self.operation, "value") else str(self.operation)
        if not self.success:
            err_msg = self.error or self.message or "Unknown error"
            return f"File operation [{op_name}] failed: {err_msg}"

        if self.operation == FileOperation.LIST:
            count = len(self.data) if isinstance(self.data, list) else 0
            trunc_note = " (truncated to limit)" if self.truncated else ""
            lines = [f"Found {count} items{trunc_note}:"]
            if isinstance(self.data, list):
                for item in self.data[:25]:
                    if isinstance(item, dict):
                        kind = "[DIR]" if item.get("is_dir") else "[FILE]"
                        sz = f" ({item.get('size_bytes', 0)} bytes)" if not item.get("is_dir") else ""
                        lines.append(f"- {kind} {item.get('name')}{sz}")
                    elif isinstance(item, FileInfo):
                        kind = "[DIR]" if item.is_dir else "[FILE]"
                        sz = f" ({item.size_bytes} bytes)" if not item.is_dir else ""
                        lines.append(f"- {kind} {item.name}{sz}")
                if count > 25:
                    lines.append(f"... and {count - 25} more items.")
            return "\n".join(lines)

        elif self.operation == FileOperation.SEARCH:
            count = len(self.data) if isinstance(self.data, list) else 0
            trunc_note = " (truncated to limit)" if self.truncated else ""
            lines = [f"Found {count} matching files{trunc_note}:"]
            if isinstance(self.data, list):
                for item in self.data[:25]:
                    name = item.get("name") if isinstance(item, dict) else getattr(item, "name", str(item))
                    path = item.get("path") if isinstance(item, dict) else getattr(item, "path", "")
                    lines.append(f"- {name} ({path})")
                if count > 25:
                    lines.append(f"... and {count - 25} more results.")
            return "\n".join(lines)

        elif self.operation == FileOperation.READ:
            path = self.metadata.get("path", "")
            size = self.metadata.get("size_bytes", 0)
            trunc_note = " [Truncated]" if self.truncated else ""
            content = str(self.data or "")
            preview = content if len(content) <= 3000 else content[:3000] + "\n... [content truncated]"
            return f"Read {path} ({size} bytes){trunc_note}:\n\n{preview}"

        elif self.operation == FileOperation.METADATA:
            if isinstance(self.data, (dict, FileMetadata)):
                d = self.data if isinstance(self.data, dict) else self.data.model_dump()
                return f"File Metadata for {d.get('name')}:\n" + json.dumps(d, indent=2)
            return self.message

        else:
            return self.message or f"Operation [{op_name}] completed successfully."
