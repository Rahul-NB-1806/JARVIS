"""Security policies, directory confinement, and path traversal defenses for File Handling."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

# Patterns to mask sensitive information from logs and error messages
_SECRET_PATTERNS = [
    re.compile(r'(?i)(?:api[_-]?key|bearer|token|secret|password|passwd|auth)[\s:=]+([A-Za-z0-9_\-\.]{8,})'),
    re.compile(r'tvly-[A-Za-z0-9_\-]{16,}'),
    re.compile(r'ghp_[A-Za-z0-9_\-]{20,}'),
    re.compile(r'sk-[A-Za-z0-9_\-]{20,}'),
]


class FileSecurityPolicy:
    """
    Enforces strict filesystem confinement and access control.
    
    Rules:
    1. Operations are strictly restricted to explicitly authorized directory roots.
    2. Default roots prefer a dedicated workspace directory (e.g. ./workspace or JARVIS_WORKSPACE)
       rather than the codebase root or current working directory.
    3. Path traversal (e.g. '../', '/etc/passwd', absolute escapes) is strictly blocked.
    4. Symbolic links (including nested links inside directories) pointing outside authorized
       roots are strictly rejected.
    5. Destructive operations (overwriting files or directory trees) require explicit confirmation.
       Directory tree overwriting requires distinct directory-level confirmation.
    6. Residual platform limitations: On Windows, atomic open flags like O_NOFOLLOW are not
       universally available across all filesystem primitives; validation is enforced immediately
       prior to operations, and internal symlinks are verified before traversal.
    7. Secrets in filenames, messages, or logs are scrubbed.
    """

    def __init__(
        self,
        allowed_roots: Optional[Sequence[Union[str, Path]]] = None,
        max_file_size_bytes: int = 10 * 1024 * 1024,  # 10 MB default max file size limit
        max_read_bytes: int = 2 * 1024 * 1024,        # 2 MB default max read content
    ):
        self.max_file_size_bytes = max_file_size_bytes
        self.max_read_bytes = max_read_bytes

        # Configure allowed roots
        if allowed_roots is not None:
            valid_roots: List[Path] = []
            for r in allowed_roots:
                p = Path(r).resolve()
                valid_roots.append(p)
            if not valid_roots:
                raise ValueError("Allowed roots list cannot be empty when explicitly specified.")
            self.allowed_roots = valid_roots
        else:
            # Check environment variable
            env_roots = os.environ.get("JARVIS_ALLOWED_FILE_ROOTS", "")
            if env_roots.strip():
                parsed: List[Path] = []
                separators = [os.pathsep, ","]
                raw_parts = [env_roots]
                for sep in separators:
                    new_parts = []
                    for part in raw_parts:
                        new_parts.extend(part.split(sep))
                    raw_parts = new_parts

                for p_str in raw_parts:
                    p_clean = p_str.strip()
                    if p_clean:
                        parsed.append(Path(p_clean).resolve())

                if not parsed:
                    raise ValueError(
                        "Configured JARVIS_ALLOWED_FILE_ROOTS contains no valid paths."
                    )
                self.allowed_roots = parsed
            else:
                # Dedicated, isolated workspace directory - NOT Path.cwd()
                workspace_env = os.environ.get("JARVIS_WORKSPACE")
                if workspace_env and workspace_env.strip():
                    default_ws = Path(workspace_env.strip()).resolve()
                else:
                    default_ws = (Path.cwd() / "workspace").resolve()
                try:
                    default_ws.mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    logger.warning("Could not auto-create default workspace '%s': %s", default_ws, e)
                self.allowed_roots = [default_ws]

        logger.info(
            "FileSecurityPolicy initialized with %d allowed root(s): %s",
            len(self.allowed_roots),
            [str(r) for r in self.allowed_roots],
        )

    def add_allowed_root(self, root: Union[str, Path]) -> None:
        """Add an authorized directory root."""
        resolved = Path(root).resolve()
        if resolved not in self.allowed_roots:
            self.allowed_roots.append(resolved)

    def is_path_allowed(self, path: Union[str, Path]) -> bool:
        """Check whether a path resolves strictly inside one of the allowed roots."""
        try:
            self.validate_path(path)
            return True
        except (PermissionError, ValueError):
            return False

    def validate_path(
        self,
        target_path: Union[str, Path],
        must_exist: bool = False,
        allow_symlink_escape: bool = False,
    ) -> Path:
        """
        Validate and canonicalize a path against allowed roots.
        
        Args:
            target_path: Input relative or absolute path.
            must_exist: If True, target must exist on the filesystem.
            allow_symlink_escape: If False, symlink target must also resolve inside allowed roots.
            
        Returns:
            Resolved, canonical Path object.
            
        Raises:
            PermissionError: If path attempts to escape allowed roots or targets an unauthorized symlink.
            FileNotFoundError: If must_exist is True and path does not exist.
        """
        raw_path = Path(target_path)

        # If path is relative, resolve it against the primary allowed root
        if not raw_path.is_absolute():
            candidate = (self.allowed_roots[0] / raw_path).resolve()
        else:
            candidate = raw_path.resolve()

        # Check confinement against all allowed roots
        is_confined = any(self._is_subpath(candidate, root) for root in self.allowed_roots)
        if not is_confined:
            safe_repr = self.sanitize_text(str(target_path))
            raise PermissionError(
                f"Access denied: path '{safe_repr}' is outside authorized directories."
            )

        # Check for symbolic link traversal
        if raw_path.is_symlink() or (candidate.exists() and os.path.islink(candidate)):
            if not allow_symlink_escape:
                try:
                    real_dest = candidate.resolve(strict=False)
                    if not any(self._is_subpath(real_dest, root) for root in self.allowed_roots):
                        raise PermissionError(
                            f"Access denied: symbolic link '{raw_path.name}' points outside authorized directories."
                        )
                except Exception as e:
                    if isinstance(e, PermissionError):
                        raise
                    raise PermissionError(f"Access denied: could not safely resolve symbolic link: {e}")

        if must_exist and not candidate.exists():
            raise FileNotFoundError(f"File or directory not found: '{self.sanitize_text(str(candidate))}'")

        return candidate

    def validate_symlink(self, symlink_path: Union[str, Path]) -> Path:
        """
        Specifically validate that a symbolic link does not target an unauthorized path.
        
        Returns:
            The resolved target path if allowed.
            
        Raises:
            PermissionError: If the link resolves outside authorized directory roots.
        """
        p = Path(symlink_path)
        if not os.path.islink(p) and not p.is_symlink():
            return p.resolve()

        try:
            target = p.resolve()
            if not any(self._is_subpath(target, root) for root in self.allowed_roots):
                raise PermissionError(
                    f"Access denied: symbolic link '{p.name}' targets path outside authorized directories."
                )
            return target
        except PermissionError:
            raise
        except Exception as e:
            raise PermissionError(f"Access denied: unable to resolve symbolic link '{p.name}': {e}")

    def check_overwrite_allowed(
        self,
        target_path: Union[str, Path],
        overwrite: bool = False,
        confirm_overwrite: bool = False,
        confirm_dir_overwrite: bool = False,
    ) -> None:
        """
        Enforce safety check before writing or modifying existing files or directories.
        
        Raises:
            FileExistsError: If target exists and appropriate overwrite confirmation was not provided.
        """
        path = Path(target_path)
        if path.exists():
            if path.is_dir():
                if not confirm_dir_overwrite:
                    safe_name = self.sanitize_text(path.name)
                    raise FileExistsError(
                        f"Target '{safe_name}' is an existing directory. Overwriting a directory tree "
                        f"requires explicit directory overwrite confirmation ('confirm_dir_overwrite=True')."
                    )
            else:
                if not (overwrite or confirm_overwrite):
                    safe_name = self.sanitize_text(path.name)
                    raise FileExistsError(
                        f"File '{safe_name}' already exists. Explicit overwrite confirmation ('overwrite=True') is required."
                    )

    @staticmethod
    def _is_subpath(child: Path, parent: Path) -> bool:
        """Check if child path is equal to or located within parent directory."""
        try:
            child.relative_to(parent)
            return True
        except ValueError:
            return False

    @classmethod
    def sanitize_text(cls, text: str) -> str:
        """Mask potential secrets, tokens, or passwords from logs and messages."""
        if not text:
            return ""
        sanitized = text
        for pattern in _SECRET_PATTERNS:
            sanitized = pattern.sub(r'***REDACTED***', sanitized)
        return sanitized
