"""Build script to package DocScanner into dist/DocScanner.exe."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    spec_file = root / "DocScanner.spec"
    if not spec_file.exists():
        print("Error: DocScanner.spec not found.", file=sys.stderr)
        return 1

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(spec_file),
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(root))
    if result.returncode != 0:
        return result.returncode

    exe_path = root / "dist" / "DocScanner.exe"
    if exe_path.exists():
        size_mb = exe_path.stat().st_size / (1024 * 1024)
        print(f"\nBuild succeeded: {exe_path} ({size_mb:.1f} MB)")
        return 0

    print("Build finished, but dist/DocScanner.exe was not found.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
