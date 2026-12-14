"""Clean, secure ZIP packaging utility for Jarvis.

Excludes:
- All .env files (e.g. .env, .env.local, .env.production), preserving only .env.example / .env.template
- VCS directories (.git/, .github/)
- Virtual environments (.venv/, venv/, env/, ENV/)
- Caches and build artifacts (__pycache__/, .pytest_cache/, .coverage, htmlcov/)
- Local databases and vector files (*.db, *.sqlite, *.sqlite3)
- Local memory and backup files (.jarvis_memory.json, *.bak, *.tmp)
- Temporary artifacts and working dirs (temp/)
- IDE configurations (.idea/, .vscode/)

Performs strict post-packaging verification: programmatically inspects every
archive member and raises an exception / removes the archive if any prohibited
file is detected.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Set, Tuple

# Explicitly allowed environment template filenames
ALLOWED_ENV_TEMPLATES: Set[str] = {
    ".env.example",
    ".env.template",
    ".env.sample",
}

# Directory names to completely skip
PROHIBITED_DIR_NAMES: Set[str] = {
    ".git",
    ".github",
    ".svn",
    ".hg",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "venv",
    ".venv",
    "env",
    "ENV",
    ".idea",
    ".vscode",
    ".coverage",
    "htmlcov",
    "temp",
}

# File patterns to exclude
PROHIBITED_FILE_PATTERNS: List[str] = [
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.bak",
    "*.tmp",
    "*.swp",
    ".jarvis_memory.json*",
    ".coverage",
    ".DS_Store",
    "Thumbs.db",
]


def is_path_prohibited(rel_path: Path) -> Tuple[bool, str]:
    """Check if a relative file path is prohibited from being packaged.

    Returns:
        (is_prohibited, reason)
    """
    parts = rel_path.parts
    filename = rel_path.name
    filename_lower = filename.lower()

    # 1. Check directory components
    for part in parts[:-1]:
        if part in PROHIBITED_DIR_NAMES or part.lower() in PROHIBITED_DIR_NAMES:
            return True, f"Directory '{part}' is in prohibited directories list"

    # 2. Check environment files
    if filename_lower == ".env" or filename_lower.startswith(".env."):
        if filename_lower in {t.lower() for t in ALLOWED_ENV_TEMPLATES}:
            return False, ""
        return True, f"Environment file '{filename}' contains potential secrets"

    # 3. Check prohibited filename patterns
    for pattern in PROHIBITED_FILE_PATTERNS:
        if fnmatch.fnmatch(filename_lower, pattern.lower()):
            return True, f"Filename '{filename}' matches prohibited pattern '{pattern}'"

    return False, ""


def validate_archive(zip_path: Path | str) -> List[str]:
    """Inspect all entries in a zip archive and return a list of prohibited entries found."""
    zip_path = Path(zip_path).resolve()
    prohibited_found: List[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            # Skip pure directory entries
            if info.is_dir() or info.filename.endswith("/"):
                continue

            # Strip leading top-level folder if packaged with arcname
            entry_path = Path(info.filename)
            # Check the full entry path or relative subpaths
            is_proh, reason = is_path_prohibited(entry_path)
            if not is_proh and len(entry_path.parts) > 1:
                # Also check path without archive root prefix
                is_proh, reason = is_path_prohibited(Path(*entry_path.parts[1:]))

            if is_proh:
                prohibited_found.append(f"{info.filename} ({reason})")

    return prohibited_found


def package_project(
    source_dir: Path | str,
    output_zip: Path | str,
    prefix: str = "Jarvis",
    verbose: bool = False,
) -> Path:
    """Package the project into a clean zip archive excluding sensitive configuration.

    Args:
        source_dir: Root directory of the project to package.
        output_zip: Target zip file path.
        prefix: Root folder name inside the zip archive (e.g. 'Jarvis').
        verbose: Print included files if True.

    Returns:
        Canonical Path to the validated zip file.

    Raises:
        ValueError: If prohibited files are detected during post-packaging verification.
    """
    source_path = Path(source_dir).resolve()
    target_zip = Path(output_zip).resolve()

    if not source_path.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_path}")

    # Ensure parent directory for target zip exists
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    included_count = 0
    excluded_count = 0

    # Write archive
    temp_zip = target_zip.with_suffix(".tmp.zip")
    try:
        with zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(source_path):
                # Filter dirs in-place to avoid traversing into prohibited directories
                dirs[:] = [
                    d for d in dirs
                    if d not in PROHIBITED_DIR_NAMES and d.lower() not in PROHIBITED_DIR_NAMES
                ]

                rel_root = Path(root).relative_to(source_path)

                for file in files:
                    rel_file = rel_root / file
                    is_proh, reason = is_path_prohibited(rel_file)

                    if is_proh:
                        excluded_count += 1
                        if verbose:
                            print(f"[EXCLUDED] {rel_file} ({reason})")
                        continue

                    # Safe file to include
                    abs_file = Path(root) / file
                    # Avoid packaging the output zip itself if inside source_dir
                    if abs_file.resolve() == target_zip or abs_file.resolve() == temp_zip:
                        continue

                    arcname = f"{prefix}/{rel_file.as_posix()}" if prefix else rel_file.as_posix()
                    zf.write(abs_file, arcname=arcname)
                    included_count += 1
                    if verbose:
                        print(f"[INCLUDED] {arcname}")

        # Post-packaging programmatic verification
        violations = validate_archive(temp_zip)
        if violations:
            if temp_zip.exists():
                temp_zip.unlink()
            raise ValueError(
                f"Packaging verification failed! Found {len(violations)} prohibited item(s):\n"
                + "\n".join(f"  - {v}" for v in violations)
            )

        # Atomic replace
        if target_zip.exists():
            target_zip.unlink()
        temp_zip.replace(target_zip)

    except Exception:
        if temp_zip.exists():
            temp_zip.unlink()
        raise

    if verbose or not sys.flags.quiet:
        print(
            f"Successfully created clean archive: {target_zip} "
            f"({included_count} files included, {excluded_count} excluded)"
        )

    return target_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Jarvis into a secure, clean zip archive.")
    parser.add_argument(
        "--source", "-s",
        type=str,
        default=".",
        help="Source directory (defaults to current directory)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="dist/jarvis_clean.zip",
        help="Output zip path (defaults to dist/jarvis_clean.zip)",
    )
    parser.add_argument(
        "--prefix", "-p",
        type=str,
        default="Jarvis",
        help="Root folder inside archive (defaults to 'Jarvis')",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output",
    )
    parser.add_argument(
        "--verify-only",
        type=str,
        default=None,
        help="Inspect and verify an existing zip archive without creating a new one",
    )

    args = parser.parse_args()

    if args.verify_only:
        violations = validate_archive(args.verify_only)
        if violations:
            print(f"VERIFICATION FAILED: {len(violations)} prohibited item(s) found:")
            for v in violations:
                print(f"  - {v}")
            sys.exit(1)
        else:
            print(f"VERIFICATION PASSED: Archive '{args.verify_only}' is clean.")
            sys.exit(0)

    try:
        package_project(
            source_dir=args.source,
            output_zip=args.output,
            prefix=args.prefix,
            verbose=args.verbose,
        )
    except Exception as e:
        print(f"Packaging failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
