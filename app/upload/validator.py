"""
PDF Upload Validator for CiteGuard.

Validates uploaded PDF files for safe ingestion into the document corpus.
Uses only standard library and existing dependencies (no new packages).
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# Constants
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
PDF_HEADER = b'%PDF'
ALLOWED_EXTENSIONS = {'.pdf'}


@dataclass
class ValidationResult:
    """Result of PDF validation."""

    is_valid: bool
    errors: list[str]
    sanitized_filename: Optional[str] = None
    safe_path: Optional[Path] = None


class PDFUploadValidator:
    """
    Validates PDF files for safe upload and ingestion.

    Validates:
    - File extension (.pdf only)
    - File size (max 10 MB)
    - PDF magic bytes (%PDF header)
    - Non-empty file
    - Sanitized filename
    - No path traversal
    - No duplicate filename
    """

    def __init__(self, upload_dir: str, existing_files: Optional[set] = None):
        """
        Initialize validator.

        Args:
            upload_dir: Directory where uploads will be stored
            existing_files: Set of filenames already in use (to prevent overwrites)
        """
        self.upload_dir = Path(upload_dir)
        self.existing_files = existing_files or set()

        # Ensure upload directory exists
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def validate(self, filename: str, content_type: str, file_size: int) -> ValidationResult:
        """
        Validate an uploaded PDF file.

        Args:
            filename: Original filename from upload
            content_type: MIME type from upload (not trusted)
            file_size: Size of uploaded file in bytes

        Returns:
            ValidationResult with validation status and sanitized path
        """
        errors = []

        # 1. Check for empty filename
        if not filename or not filename.strip():
            errors.append("Filename is required")
            return ValidationResult(is_valid=False, errors=errors)

        # 2. Check file extension
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"Invalid file type: {ext or 'none'}. Only .pdf files are allowed")
            return ValidationResult(is_valid=False, errors=errors)

        # 3. Check file size
        if file_size == 0:
            errors.append("File is empty")
            return ValidationResult(is_valid=False, errors=errors)

        if file_size > MAX_FILE_SIZE_BYTES:
            size_mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
            errors.append(f"File exceeds maximum size of {size_mb:.0f} MB")
            return ValidationResult(is_valid=False, errors=errors)

        # 4. Sanitize filename
        sanitized = self._sanitize_filename(filename)
        if sanitized is None:
            errors.append("Filename contains invalid characters")
            return ValidationResult(is_valid=False, errors=errors)

        # 5. Check for duplicates
        if sanitized in self.existing_files:
            errors.append(f"A file named '{sanitized}' already exists")
            return ValidationResult(is_valid=False, errors=errors, sanitized_filename=sanitized)

        # Build safe path
        safe_path = self.upload_dir / sanitized

        return ValidationResult(
            is_valid=True,
            errors=[],
            sanitized_filename=sanitized,
            safe_path=safe_path,
        )

    @staticmethod
    def validate_magic_bytes(file_obj) -> Tuple[bool, Optional[str]]:
        """
        Validate PDF magic bytes by reading first few bytes.

        Does NOT read the entire file - only enough to check header.

        Args:
            file_obj: File-like object (must support seek and read)

        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            # Save current position
            current_pos = file_obj.tell()

            # Read first 4 bytes for PDF header
            header = file_obj.read(4)

            # Restore position
            file_obj.seek(current_pos)

            if len(header) < 4:
                return False, "File too small to be a valid PDF"

            if header != PDF_HEADER:
                return False, "Invalid PDF file: missing PDF header"

            return True, None

        except Exception as e:
            return False, f"Error reading file: {type(e).__name__}"

    @staticmethod
    def _sanitize_filename(filename: str) -> Optional[str]:
        """
        Sanitize filename to prevent path traversal and unsafe characters.

        Rules:
        - Keep only alphanumeric, underscore, hyphen, and .pdf extension
        - Remove path separators and parent directory references
        - Ensure .pdf extension

        Args:
            filename: Original filename

        Returns:
            Sanitized filename or None if completely invalid
        """
        # Get basename (remove any path components)
        basename = os.path.basename(filename)

        # Remove any remaining path traversal attempts
        basename = basename.replace('..', '').replace('/', '').replace('\\', '')

        # Remove parent directory references
        while '..' in basename:
            basename = basename.replace('..', '')

        # Keep only safe characters
        safe_chars = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', basename)

        # Ensure it ends with .pdf
        if not safe_chars.lower().endswith('.pdf'):
            safe_chars += '.pdf'

        # Remove leading dots and underscores
        safe_chars = safe_chars.lstrip('._')

        # Final check
        if not safe_chars or safe_chars == '.pdf':
            return None

        return safe_chars


def validate_upload(
    upload_dir: str,
    filename: str,
    content_type: str,
    file_size: int,
    file_obj=None,
    existing_files: Optional[set] = None,
) -> ValidationResult:
    """
    Convenience function to validate an uploaded PDF.

    Args:
        upload_dir: Directory for uploads
        filename: Original filename
        content_type: MIME type (not trusted)
        file_size: File size in bytes
        file_obj: Optional file-like object for magic byte validation
        existing_files: Set of existing filenames

    Returns:
        ValidationResult
    """
    validator = PDFUploadValidator(upload_dir, existing_files)

    # Basic validation
    result = validator.validate(filename, content_type, file_size)

    # If basic validation failed, return early
    if not result.is_valid:
        return result

    # Magic byte validation if file object provided
    if file_obj is not None and result.is_valid:
        magic_valid, magic_error = PDFUploadValidator.validate_magic_bytes(file_obj)
        if not magic_valid:
            return ValidationResult(
                is_valid=False,
                errors=[magic_error] if magic_error else ["Invalid PDF file"],
                sanitized_filename=result.sanitized_filename,
            )

    return result