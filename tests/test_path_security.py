"""Regression tests for Grok-MCP local file path containment (CWE-22)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from path_security import (  # noqa: E402
    AUDIO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    validate_local_file_path,
)


class TestPathSecurity(unittest.TestCase):
    def test_blocks_dotenv_and_private_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env_file = root / ".env"
            env_file.write_text("XAI_API_KEY=secret\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_local_file_path(str(env_file))

            ssh_dir = root / ".ssh"
            ssh_dir.mkdir()
            key_file = ssh_dir / "id_rsa"
            key_file.write_text("PRIVATE KEY", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_local_file_path(str(key_file))

            pem_file = root / "server.pem"
            pem_file.write_text("PEM", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_local_file_path(str(pem_file))

    def test_enforces_allowed_dir_containment_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            allowed = base / "workspace"
            allowed.mkdir()
            inside = allowed / "photo.png"
            inside.write_bytes(b"\x89PNG\r\n")
            outside = base / "outside.png"
            outside.write_bytes(b"\x89PNG\r\n")

            with mock.patch.dict(os.environ, {"GROK_MCP_ALLOWED_DIR": str(allowed)}):
                ok = validate_local_file_path(str(inside), allowed_extensions=IMAGE_EXTENSIONS)
                self.assertEqual(ok, inside.resolve())

                with self.assertRaises(ValueError):
                    validate_local_file_path(
                        str(allowed / ".." / "outside.png"),
                        allowed_extensions=IMAGE_EXTENSIONS,
                    )

    def test_enforces_media_extension_allowlists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            txt = root / "notes.txt"
            txt.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_local_file_path(str(txt), allowed_extensions=IMAGE_EXTENSIONS)
            with self.assertRaises(ValueError):
                validate_local_file_path(str(txt), allowed_extensions=VIDEO_EXTENSIONS)
            with self.assertRaises(ValueError):
                validate_local_file_path(str(txt), allowed_extensions=AUDIO_EXTENSIONS)

            mp3 = root / "clip.mp3"
            mp3.write_bytes(b"ID3")
            self.assertEqual(
                validate_local_file_path(str(mp3), allowed_extensions=AUDIO_EXTENSIONS),
                mp3.resolve(),
            )


if __name__ == "__main__":
    unittest.main()
