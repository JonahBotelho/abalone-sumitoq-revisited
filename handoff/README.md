# Handoff notes

Short records of finished work, so anyone picking the project up, person or AI, knows what exists, what was measured and what was already tried.

Add one file per finished step, named `YYYY-MM-DD-topic.md`. Each file should cover:

- what changed and on which branch or commit
- the numbers behind each decision, with game counts and Elo intervals
- what was tried and ruled out, so nobody repeats it
- how to reproduce or rebuild it, and the gotchas

Longer reference material belongs in [docs/](../docs/). Link to it from here instead of copying it.

## Index

| Date | Topic | Branch |
| --- | --- | --- |
| 2027-01-02 | [Captures decide at the move limit, and separate match clocks](2027-01-02-move-limit.md) | `perf/stronger-eval` |
| 2027-01-01 | [Opening book at depth 40, and more ideas measured](2027-01-01-depth-40-book.md) | `perf/stronger-eval` |
| 2027-01-01 | [Past depth 30, and thinking on the human's turn](2027-01-01-past-depth-30.md) | `perf/stronger-eval` |
| 2026-12-31 | [Depth 30 inside a five-second turn](2026-12-31-depth-30.md) | `perf/stronger-eval` |
| 2026-12-31 | [Bigger evaluation network and a table that carries over between turns](2026-12-31-deeper-engine.md) | `perf/stronger-eval` |
| 2026-12-19 | [Shared C search speed and strategy trials](2026-12-19-search-optimization.md) | `perf/optimization-improvements` |
| 2026-12-18 | [Learned evaluation network for `tournament-belgian-3`](2026-12-18-learned-eval.md) | `feat/learned-eval` |
