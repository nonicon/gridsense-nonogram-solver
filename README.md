[![Nonogram Solver 2026](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/nonicon/gridsense-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/nonicon/gridsense-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# GridSense

GridSense is an exact nonogram (paint-by-numbers) solver. One program answers
a whole set of puzzles in a single run: it reads each instance's `puzzle.txt`
and writes the solved grid to `solution.txt`.

## How it works

- **Exact line solver.** For every row and column, a dynamic program over the
  block clues enumerates every placement consistent with the cells known so
  far. A cell is forced when all consistent placements agree on it. The
  program also counts placements, which drives the search heuristics.
- **Propagation.** Solved lines enqueue the lines crossing them, so forced
  cells cascade over rows and columns to a fixed point.
- **Search.** When propagation stalls, the solver branches on whole lines: it
  takes the most constrained line with few enough consistent placements and
  tries each placement in turn, falling back to branching on a single cell
  when no line qualifies. Placement order is shuffled with a fixed-seed
  generator, and a search that spends its node budget restarts from a fresh
  seed, so different regions of the solution space are sampled.
- **Deterministic budget.** The work is budgeted by counters (line solves and
  search nodes per puzzle), never by the wall clock, so two executions of the
  program always write identical bytes.

## Usage

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for
every instance id. The directories can be overridden:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Requires Node 22 or later. The program uses only Node's built-in modules and
ships as a single file; there is nothing to install.

## Answer format

`solution.txt` holds one line per row, top to bottom, each exactly the
puzzle's width of cells: `#` for a filled cell, `.` for an empty one, with a
newline after each line. A puzzle that cannot be solved within its work
budget still gets a well-formed answer (unknown cells written as empty), so
the run stays valid for the other instances.

## License

MIT. See [LICENSE](LICENSE).
