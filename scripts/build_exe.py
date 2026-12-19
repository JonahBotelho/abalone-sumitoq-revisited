"""Build and verify the standalone SumitoQ executable with PyInstaller."""

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SPEC_PATH = REPO_ROOT / "SumitoQ.spec"
STATIC_DIR = REPO_ROOT / "abalone" / "static"
EXPORT_AGENTS_SCRIPT = SCRIPT_DIR / "export_agents.py"
REQUIRED_STATIC_FILES = (
    "index.html",
    "script.js",
    "session.js",
    "engine-worker.js",
    "style.css",
    "agents.json",
    "opening-book.json",
    "wasm/abalone_engine.js",
    "wasm/abalone_engine.wasm",
    "wasm/abalone_engine_st.js",
    "wasm/abalone_engine_st.wasm",
    "wasm/abalone_engine_st_scalar.js",
    "wasm/abalone_engine_st_scalar.wasm",
)


def _require_pyinstaller() -> None:
    if importlib.util.find_spec("PyInstaller") is None:
        raise RuntimeError(
            f"PyInstaller is not installed for {sys.executable}. "
            f'Install it with: "{sys.executable}" -m pip install pyinstaller'
        )


def _check_static_assets() -> None:
    missing = [rel for rel in REQUIRED_STATIC_FILES if not (STATIC_DIR / rel).is_file()]
    if missing:
        joined = ", ".join(missing)
        hint = (
            "Restore opening-book.json from the repository or rebuild it with scripts/build_opening_book.py."
            if "opening-book.json" in missing else "Run `python scripts/build_wasm.py` first."
        )
        raise FileNotFoundError(
            f"Missing static/Wasm assets under {STATIC_DIR}: {joined}. {hint}"
        )


def _verify_executable(exe_path: Path) -> None:
    if not exe_path.is_file():
        raise FileNotFoundError(f"Expected packaged executable at {exe_path}, but it was not created.")

    from PyInstaller.archive.readers import CArchiveReader

    archive_entries = {name.replace("\\", "/") for name in CArchiveReader(str(exe_path)).toc}
    has_native = any(
        entry.startswith("abalone/_native") and entry.endswith((".pyd", ".so", ".dylib"))
        for entry in archive_entries
    )
    if not has_native:
        raise RuntimeError(
            f"{exe_path.name} is missing the compiled abalone._native extension. "
            "Rebuild the native extension with the same Python interpreter and retry."
        )

    missing_bundled = [
        f"abalone/static/{rel}"
        for rel in REQUIRED_STATIC_FILES
        if f"abalone/static/{rel}" not in archive_entries
    ]
    if missing_bundled:
        raise RuntimeError(f"{exe_path.name} is missing bundled static assets: {', '.join(missing_bundled)}")

    print(f"Smoke-testing {exe_path.name} state...", flush=True)
    result = subprocess.run(
        [str(exe_path), "state"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or "Legal moves (unique): 44" not in result.stdout:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{exe_path.name} smoke test failed (exit {result.returncode}): {detail}")


def build_exe(
    *,
    skip_native: bool = False,
    skip_agents: bool = False,
    skip_verify: bool = False,
    clean: bool = True,
    distpath: Path | None = None,
    workpath: Path | None = None,
) -> Path:
    """Build `SumitoQ.exe` from `SumitoQ.spec` and optionally verify the output."""
    _require_pyinstaller()
    if not SPEC_PATH.is_file():
        raise FileNotFoundError(f"PyInstaller spec not found at {SPEC_PATH}")

    if not skip_native:
        print(f"Building abalone._native with {sys.executable}...", flush=True)
        subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            check=True,
            cwd=REPO_ROOT,
        )

    if not skip_agents:
        print("Refreshing abalone/static/agents.json...", flush=True)
        subprocess.run(
            [sys.executable, str(EXPORT_AGENTS_SCRIPT)],
            check=True,
            cwd=REPO_ROOT,
        )

    _check_static_assets()

    resolved_dist = (distpath or (REPO_ROOT / "dist")).resolve()
    resolved_work = (workpath or (REPO_ROOT / "build")).resolve()
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(resolved_dist),
        "--workpath",
        str(resolved_work),
    ]
    if clean:
        command.append("--clean")
    command.append(str(SPEC_PATH))

    print(f"Packaging executable from {SPEC_PATH.name}...", flush=True)
    subprocess.run(command, check=True, cwd=REPO_ROOT)

    exe_name = "SumitoQ.exe" if sys.platform == "win32" else "SumitoQ"
    exe_path = resolved_dist / exe_name
    if not skip_verify:
        _verify_executable(exe_path)

    size_mb = exe_path.stat().st_size / (1024 * 1024)
    print(f"Built {exe_path} ({size_mb:.2f} MB)", flush=True)
    return exe_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-native", action="store_true", help="Skip rebuilding abalone._native before packaging")
    parser.add_argument("--skip-agents", action="store_true", help="Keep the existing abalone/static/agents.json")
    parser.add_argument("--skip-verify", action="store_true", help="Skip archive inspection and state smoke test")
    parser.add_argument("--no-clean", action="store_true", help="Reuse PyInstaller cache instead of passing --clean")
    parser.add_argument("--distpath", type=Path, default=None, help="Output directory (defaults to dist/)")
    parser.add_argument("--workpath", type=Path, default=None, help="PyInstaller build directory (defaults to build/)")
    args = parser.parse_args()

    try:
        build_exe(
            skip_native=args.skip_native,
            skip_agents=args.skip_agents,
            skip_verify=args.skip_verify,
            clean=not args.no_clean,
            distpath=args.distpath,
            workpath=args.workpath,
        )
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Executable build failed: {exc}\n")


if __name__ == "__main__":
    main()
