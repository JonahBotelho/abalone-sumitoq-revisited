"""Build the threaded and fallback Abalone engines with Emscripten."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from export_agents import FEATURE_ORDER, REPO_ROOT, export_agents

NATIVE_DIR = REPO_ROOT / "abalone" / "_native_src"
OUTPUT_DIR = REPO_ROOT / "abalone" / "static" / "wasm"
SOURCES = [NATIVE_DIR / name for name in ("tables.c", "movegen.c", "eval.c", "search.c", "wasm_api.c")]
EXPORTED_FUNCTIONS = [
    "_malloc",
    "_free",
    "_wasm_init",
    "_wasm_is_threaded",
    "_wasm_set_max_threads",
    "_wasm_cancel_flag",
    "_wasm_generate_legal_moves",
    "_wasm_apply_move",
    "_wasm_evaluate_weighted",
    "_wasm_search_result_size",
    "_wasm_root_candidate_size",
    "_wasm_search_weighted",
]
EXPORTED_RUNTIME_METHODS = ["HEAPU8", "HEAP32", "HEAPF64"]
COMMON_FLAGS = [
    "-O3",
    "-flto",
    "-DNDEBUG",
    "-sSTACK_SIZE=2097152",
    "-sALLOW_MEMORY_GROWTH=1",
    "-sMAXIMUM_MEMORY=268435456",
    "-sMODULARIZE=1",
    "-sEXPORT_ES6=1",
    "-sENVIRONMENT=web,worker,node",
    f"-sEXPORTED_FUNCTIONS={','.join(EXPORTED_FUNCTIONS)}",
    f"-sEXPORTED_RUNTIME_METHODS={','.join(EXPORTED_RUNTIME_METHODS)}",
]
# Emscripten lowers the shared SSE2 kernel to SIMD128. Keep the portable
# single-threaded build loadable when the browser can't validate SIMD.
# Vectorizing the search loops slows down presets with no network. Keep
# explicit SIMD in the evaluator and let the bitboard loops stay scalar.
SIMD_FLAGS = ["-msimd128", "-msse2", "-fno-vectorize"]
SINGLE_FLAGS = ["-DABALONE_SINGLE_THREADED=1", "-sINITIAL_MEMORY=33554432"]
# One helper per spare logical CPU, like ROOT_WORKER_DEFAULT_CAP in search.c.
POOL_SIZE = "Math.min(15,Math.max(1,(globalThis.navigator?.hardwareConcurrency||5)-1))"
BUILDS = {
    "mt": (
        "abalone_engine.js",
        ["-pthread", f"-sPTHREAD_POOL_SIZE={POOL_SIZE}", "-sDEFAULT_PTHREAD_STACK_SIZE=2097152",
         "-sINITIAL_MEMORY=134217728", *SIMD_FLAGS],
    ),
    "st": ("abalone_engine_st.js", [*SINGLE_FLAGS, *SIMD_FLAGS]),
    "scalar": ("abalone_engine_st_scalar.js", SINGLE_FLAGS),
}


def find_emcc() -> str:
    """Find the Emscripten compiler on PATH or in a standard SDK location."""
    if configured := os.environ.get("EMCC"):
        configured = os.path.expanduser(configured)
        if compiler := shutil.which(configured):
            return compiler
    if compiler := shutil.which("emcc"):
        return compiler

    candidates = []
    if emsdk := os.environ.get("EMSDK"):
        emscripten_dir = Path(emsdk).expanduser() / "upstream" / "emscripten"
        candidates.extend(emscripten_dir / name for name in ("emcc", "emcc.exe", "emcc.bat"))
    if local_app_data := os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(local_app_data) / "emsdk" / "upstream" / "emscripten" / "emcc.exe")
    candidates.extend([
        Path(r"C:\emsdk\upstream\emscripten\emcc.exe"),
        Path.home() / "emsdk" / "upstream" / "emscripten" / "emcc",
    ])
    for candidate in candidates:
        if compiler := shutil.which(str(candidate)):
            return compiler

    raise FileNotFoundError(
        "Emscripten compiler (emcc) was not found. Install and activate the Emscripten SDK "
        "from https://emscripten.org/docs/getting_started/downloads.html, then run the SDK's "
        "environment setup script or set EMCC to the full compiler path."
    )


def compiler_version(emcc: str) -> str | None:
    try:
        result = subprocess.run([emcc, "--version"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    lines = result.stdout.strip().splitlines()
    return lines[0] if lines else None


def build_wasm(modes: list[str], *, skip_agents: bool = False) -> None:
    if not skip_agents:
        export_agents()

    emcc = find_emcc()
    version = compiler_version(emcc)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        filename, flags = BUILDS[mode]
        output = OUTPUT_DIR / filename
        print(f"Building {output.name} with {emcc}", flush=True)
        subprocess.run(
            [emcc, *COMMON_FLAGS, *flags, *(str(source) for source in SOURCES), "-o", str(output)],
            check=True,
            cwd=REPO_ROOT,
        )

    metadata = {"build_modes": modes, "compiler_version": version, "feature_order": FEATURE_ORDER}
    (OUTPUT_DIR / "build_meta.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mt-only", action="store_true", help="Build only the threaded engine")
    modes.add_argument("--st-only", action="store_true", help="Build both single-threaded variants")
    parser.add_argument("--skip-agents", action="store_true", help="Keep the existing agent export")
    args = parser.parse_args()

    selected_modes = ["mt"] if args.mt_only else ["st", "scalar"] if args.st_only else list(BUILDS)
    try:
        build_wasm(selected_modes, skip_agents=args.skip_agents)
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Wasm build failed: {exc}\n")


if __name__ == "__main__":
    main()
