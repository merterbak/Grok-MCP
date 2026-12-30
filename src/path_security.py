"""Local file path containment & sensitive-file protection for Grok-MCP (CWE-22)."""

from __future__ import annotations

import os
from pathlib import Path

SENSITIVE_DIR_SEGMENTS = frozenset({
    ".ssh",
    ".aws",
    ".gnupg",
    ".gpg",
    ".kube",
    ".gcloud",
    ".docker",
    ".git",
    "keychains",
})

SENSITIVE_FILENAMES = frozenset({
    ".env",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    ".htpasswd",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "authorized_keys",
    "known_hosts",
    "credentials",
    "credentials.json",
    "secrets.json",
    "passwd",
    "shadow",
})

SENSITIVE_EXTENSIONS = frozenset({
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".kdbx",
    ".jks",
    ".keystore",
})

IMAGE_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif",
})

VIDEO_EXTENSIONS = frozenset({
    ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".mpeg", ".mpg",
})

AUDIO_EXTENSIONS = frozenset({
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".wma",
}) | VIDEO_EXTENSIONS


def is_sensitive_path(resolved: Path) -> bool:
    """Return True if *resolved* targets a sensitive credential or system path."""
    parts_lower = [p.lower() for p in resolved.parts]
    if any(seg in SENSITIVE_DIR_SEGMENTS for seg in parts_lower):
        return True
    name_lower = resolved.name.lower()
    if name_lower in SENSITIVE_FILENAMES or name_lower.startswith(".env."):
        return True
    if resolved.suffix.lower() in SENSITIVE_EXTENSIONS:
        return True
    if len(parts_lower) >= 2 and parts_lower[1] == "etc" and name_lower in {"passwd", "shadow", "sudoers"}:
        return True
    return False


def validate_local_file_path(
    raw_path: str,
    *,
    allowed_extensions: frozenset[str] | None = None,
    allowed_dir: str | None = None,
) -> Path:
    """Validate and canonicalize a local file path before reading or uploading it.

    - Resolves symlinks and ``..`` segments via ``Path.resolve(strict=True)``.
    - Rejects null bytes, directories, sensitive credential/system files, and
      disallowed file extensions.
    - When ``allowed_dir`` (or ``GROK_MCP_ALLOWED_DIR`` env var) is set,
      enforces strict directory containment via ``Path.is_relative_to``.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("File path must be a non-empty string.")
    if "\x00" in raw_path:
        raise ValueError("File path must not contain null bytes.")

    candidate = Path(raw_path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File not found: {raw_path}") from exc

    if not resolved.is_file():
        raise ValueError(f"Path must reference a regular file: {raw_path}")

    if is_sensitive_path(resolved):
        raise ValueError(
            f"Access blocked: '{resolved.name}' targets a protected credential or system path (CWE-22)."
        )

    root_setting = allowed_dir if allowed_dir is not None else os.getenv("GROK_MCP_ALLOWED_DIR", "")
    if root_setting and root_setting.strip():
        if "\x00" in root_setting:
            raise ValueError("GROK_MCP_ALLOWED_DIR is invalid.")
        root_real = Path(root_setting).expanduser().resolve(strict=True)
        if not root_real.is_dir():
            raise ValueError("GROK_MCP_ALLOWED_DIR must be an existing directory.")
        if not resolved.is_relative_to(root_real):
            raise ValueError(
                f"Access blocked: path resolves outside GROK_MCP_ALLOWED_DIR ('{root_real}')."
            )

    if allowed_extensions is not None:
        ext = resolved.suffix.lower()
        if ext not in allowed_extensions:
            raise ValueError(
                f"Unsupported file extension '{ext or '(none)'}' for this tool."
            )

    return resolved
