"""Shared game execution and progress helpers for AI benchmarking."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Dict, List, Optional, Sequence, Tuple

from ..game.board import BLACK, WHITE
from ..game.config import GameConfig
from ..game.session import GameSession

ROOT_THREADS_ENV = "ABALONE_NATIVE_ROOT_THREADS"
PARTIAL_SEARCH_SOURCES = frozenset({"timeout_partial", "timeout_fallback", "timeout_fallback_partial"})


def resolve_worker_count(requested_jobs: Optional[int], game_count: int) -> int:
    """Resolve the effective worker count for a benchmark run."""
    if game_count <= 0:
        return 0
    requested = requested_jobs if requested_jobs is not None else (os.cpu_count() or 1)
    return max(1, min(requested, game_count))


def winner_agent_id(winner: Optional[int], black_ai_id: str, white_ai_id: str) -> Optional[str]:
    """Resolve the winning AI preset identifier from the winning color."""
    if winner == BLACK:
        return black_ai_id
    if winner == WHITE:
        return white_ai_id
    return None


def run_game_session(
    black_ai_id: str,
    white_ai_id: str,
    depth: Optional[int],
    layout: str,
    move_time_s: int,
    max_moves: int,
    opening_seed: Optional[int],
    black_depth: Optional[int] = None,
    white_depth: Optional[int] = None,
    agent_weight_overrides: Optional[Dict[str, Dict[str, float]]] = None,
    telemetry_agent_ids: Optional[Sequence[str]] = None,
) -> GameSession:
    """Run a full AI-vs-AI game and return the finished session."""
    config = GameConfig(
        mode="ava",
        ai_depth=depth,
        black_ai_id=black_ai_id,
        white_ai_id=white_ai_id,
        board_layout=layout,
        max_moves=max_moves,
        player1_time_per_turn_s=move_time_s,
        player2_time_per_turn_s=move_time_s,
    )
    session = GameSession(
        config=config,
        opening_seed=opening_seed,
        agent_weight_overrides=agent_weight_overrides,
        agent_depth_overrides={
            player: player_depth
            for player, player_depth in ((BLACK, black_depth), (WHITE, white_depth))
            if player_depth is not None
        },
        telemetry_agent_ids=set(telemetry_agent_ids or ()),
    )
    session.reset()

    while not session.status()["game_over"]:
        result = session.apply_agent_move()
        if "error" in result:
            raise RuntimeError(result["error"])

    return session


def serialize_history(session: GameSession) -> List[dict]:
    """Return a JSON-serializable move history for reporting and analysis."""
    history = []
    for entry in session.move_history:
        result = entry.get("result") or {}
        history.append(
            {
                "notation": entry["move"].to_notation(pushed=bool(result.get("pushed"))),
                "player": entry.get("player"),
                "source": entry.get("source"),
                "agent_id": entry.get("agent_id"),
                "agent_label": entry.get("agent_label"),
                "duration_ms": int(entry.get("duration_ms", 0) or 0),
                "pushoff": bool(result.get("pushoff")),
                "pushed": list(result.get("pushed", [])),
                "search": entry.get("search"),
            }
        )
    return history


def format_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total_seconds = int(round(seconds))
    minutes, secs = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def progress_bar(completed: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + ("-" * width) + "]"
    filled = min(width, int((completed * width) / total))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def shutdown_executor(executor) -> None:
    """Shut down the executor and cancel queued work when supported."""
    try:
        executor.shutdown(cancel_futures=True)
    except TypeError:
        executor.shutdown()


def _share_search_threads(process_count: int):
    """Split cores between game processes so each native search doesn't take them all."""
    if ROOT_THREADS_ENV in os.environ:
        return lambda: None
    os.environ[ROOT_THREADS_ENV] = str(max(1, (os.cpu_count() or 1) // process_count))
    return lambda: os.environ.pop(ROOT_THREADS_ENV, None)


def run_parallel_jobs(
    scheduled_jobs,
    worker_count,
    run_job,
    *,
    warning_label="benchmark",
    on_complete=None,
    on_warning=None,
    executor_cls=ProcessPoolExecutor,
    as_completed_fn=as_completed,
    extra_args: Tuple = (),
) -> List[dict]:
    """Run a bounded set of jobs and finish any outstanding work after a pool failure."""
    results = []
    total = len(scheduled_jobs)
    jobs = iter(scheduled_jobs)

    def record_result(result):
        results.append(result)
        if on_complete is not None:
            on_complete(len(results), total, result)

    def warn_pool_failure(exc):
        if on_warning is not None:
            on_warning(
                f"Warning: parallel {warning_label} execution is unavailable "
                f"({exc.__class__.__name__}: {exc}). Continuing serially."
            )

    if worker_count > 1 and total:
        restore_threads = _share_search_threads(worker_count)
        try:
            executor = executor_cls(max_workers=worker_count)
        except (BrokenProcessPool, OSError, PermissionError) as exc:
            warn_pool_failure(exc)
        else:
            futures = {}
            try:
                for _ in range(min(worker_count, total)):
                    job = next(jobs)
                    futures[executor.submit(run_job, job, *extra_args)] = job

                while futures:
                    future = next(iter(as_completed_fn(list(futures))))
                    job = futures.pop(future)
                    try:
                        result = future.result()
                    except (BrokenProcessPool, OSError, PermissionError) as exc:
                        warn_pool_failure(exc)
                        jobs = iter([job, *futures.values(), *jobs])
                        break

                    record_result(result)
                    next_job = next(jobs, None)
                    if next_job is not None:
                        futures[executor.submit(run_job, next_job, *extra_args)] = next_job
            finally:
                for pending in futures:
                    pending.cancel()
                shutdown_executor(executor)
        restore_threads()

    for job in jobs:
        record_result(run_job(job, *extra_args))

    if all("index" in item for item in results):
        results.sort(key=lambda item: item["index"])
    return results
