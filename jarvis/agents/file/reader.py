"""Safe file and PDF reading utilities with resource bounding and error resilience."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class SafeFileReader:
    """
    Safely reads text documents and extracts text from PDFs without executing code.
    
    Protections:
    - Bounded read size to prevent memory exhaustion (DoS).
    - Rejection of invalid/negative limits and capping at reasonable upper bounds.
    - Encoding resilience (`errors="replace"`) across UTF-8, Latin-1, and ASCII.
    - Exact UTF-8 byte boundary preservation during truncation (preventing string/byte mismatch).
    - Defensive PDF parsing using pypdf: traps corrupt bytes, encryption, and malformed structures.
    - Read-only passive parsing: content is never executed or passed to an interpreter.
    """

    DEFAULT_MAX_BYTES = 2 * 1024 * 1024  # 2 MB default max read text
    DEFAULT_MAX_LINES = 10_000
    DEFAULT_MAX_PDF_PAGES = 100

    UPPER_BOUND_BYTES = 50 * 1024 * 1024  # 50 MB hard cap
    UPPER_BOUND_LINES = 500_000
    UPPER_BOUND_PDF_PAGES = 2_000

    @classmethod
    def _validate_limit(
        cls, value: Optional[int], param_name: str, default: int, max_val: int
    ) -> int:
        """Validate and clamp resource bounds, rejecting negative or non-positive values."""
        if value is None:
            return default
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{param_name} must be a positive integer, got {value}.")
        return min(value, max_val)

    @classmethod
    def read_text_file(
        cls,
        path: Path,
        max_bytes: Optional[int] = None,
        max_lines: Optional[int] = None,
    ) -> Tuple[str, bool, int]:
        """
        Safely read a text file.
        
        Args:
            path: Target file path (must be pre-validated by security policy).
            max_bytes: Maximum bytes to read (defaults to 2MB).
            max_lines: Maximum lines to return.
            
        Returns:
            Tuple of (content: str, truncated: bool, total_bytes_read: int)
        """
        limit_bytes = cls._validate_limit(
            max_bytes, "max_bytes", cls.DEFAULT_MAX_BYTES, cls.UPPER_BOUND_BYTES
        )
        limit_lines = cls._validate_limit(
            max_lines, "max_lines", cls.DEFAULT_MAX_LINES, cls.UPPER_BOUND_LINES
        )

        file_size = path.stat().st_size
        truncated = False

        # Read bounded raw bytes (+1 to reliably detect truncation)
        with open(path, "rb") as f:
            raw_bytes = f.read(limit_bytes + 1)

        if len(raw_bytes) > limit_bytes:
            raw_bytes = raw_bytes[:limit_bytes]
            truncated = True

        # Decode using UTF-8 with fallback/replacement to prevent UnicodeDecodeError
        try:
            text = raw_bytes.decode("utf-8", errors="replace")
        except Exception:
            text = raw_bytes.decode("latin-1", errors="replace")

        # Normalize line endings to \n
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Check line limits
        lines = text.splitlines(keepends=True)
        if len(lines) > limit_lines:
            text = "".join(lines[:limit_lines])
            truncated = True

        return text, (truncated or file_size > limit_bytes), len(raw_bytes)

    @classmethod
    def extract_pdf_text(
        cls,
        path: Path,
        max_pages: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> Tuple[str, bool, int, int]:
        """
        Safely extract text from a PDF document using pypdf.
        
        Args:
            path: Target PDF file path (must be pre-validated by security policy).
            max_pages: Maximum number of pages to extract (defaults to 100).
            max_bytes: Maximum total text bytes to return (defaults to 2MB).
            
        Returns:
            Tuple of (extracted_text: str, truncated: bool, total_pages: int, pages_processed: int)
            
        Raises:
            ValueError: If the file is not a valid or readable PDF, or limits are invalid.
            PermissionError: If the PDF is encrypted and requires a password.
        """
        page_limit = cls._validate_limit(
            max_pages, "max_pages", cls.DEFAULT_MAX_PDF_PAGES, cls.UPPER_BOUND_PDF_PAGES
        )
        byte_limit = cls._validate_limit(
            max_bytes, "max_bytes", cls.DEFAULT_MAX_BYTES, cls.UPPER_BOUND_BYTES
        )

        try:
            import pypdf
        except ImportError:
            raise RuntimeError(
                "pypdf package is not installed. PDF text extraction is unavailable."
            )

        truncated = False
        text_parts = []
        total_pages = 0
        pages_processed = 0
        current_bytes = 0

        try:
            with open(path, "rb") as f:
                reader = pypdf.PdfReader(f)

                # Check for encryption
                if reader.is_encrypted:
                    try:
                        decrypted = reader.decrypt("")
                        if decrypted == 0:
                            raise PermissionError("PDF is password-protected and cannot be read without credentials.")
                    except Exception as dec_err:
                        raise PermissionError(f"PDF is encrypted: {dec_err}")

                total_pages = len(reader.pages)
                pages_to_read = min(total_pages, page_limit)

                for idx in range(pages_to_read):
                    pages_processed += 1
                    try:
                        page = reader.pages[idx]
                        page_text = page.extract_text() or ""
                    except Exception as page_err:
                        logger.warning(
                            "Error extracting text from PDF page %d in %s: %s",
                            idx + 1, path.name, page_err
                        )
                        page_text = f"\n[Warning: Error reading page {idx + 1}: {page_err}]\n"

                    encoded_page = page_text.encode("utf-8", errors="replace")
                    text_bytes = len(encoded_page)

                    if current_bytes + text_bytes > byte_limit:
                        remaining = byte_limit - current_bytes
                        if remaining > 0:
                            # Slicing bytes directly and decoding with errors='ignore' ensures:
                            # 1) Output never exceeds byte_limit
                            # 2) Valid multibyte codepoints are kept intact without corruption
                            partial_text = encoded_page[:remaining].decode("utf-8", errors="ignore")
                            if partial_text:
                                text_parts.append(partial_text)
                                current_bytes += len(partial_text.encode("utf-8", errors="replace"))
                        truncated = True
                        break

                    text_parts.append(page_text)
                    current_bytes += text_bytes

                if pages_processed < total_pages:
                    truncated = True

        except (PermissionError, RuntimeError):
            raise
        except pypdf.errors.PdfReadError as e:
            raise ValueError(f"Malformed or corrupted PDF file: {e}")
        except Exception as e:
            raise ValueError(f"Failed to parse PDF file: {e}")

        extracted_text = "\n\n".join(text_parts).strip()
        final_encoded = extracted_text.encode("utf-8", errors="replace")
        if len(final_encoded) > byte_limit:
            extracted_text = final_encoded[:byte_limit].decode("utf-8", errors="ignore")
            truncated = True

        return extracted_text, truncated, total_pages, pages_processed
