# Working in this repo

If a `CLAUDE.local.md` sits beside this file, read it too: it holds the local machine's own rules.

An inference engine for Intel Arc Pro B70 cards (Level Zero, OpenCL C kernels compiled ahead of time with ocloc).
Tests that need model files or reference data skip (exit 77) when those are not present; `B70_DATA` names the
reference data root where a test or tool reads from it (docs/environment-variables.md).

## Code changes

- Every changed line should trace to the task. Match the surrounding code's style, naming and comment density.
- Mention unrelated dead code you notice; don't remove it.
- No single-use abstractions, and no error handling for cases that cannot happen.
- No text in the repo names internal specs, plans, catalog items, tasks or decision codes ("spec 19f", "plan 13c",
  "PERF-38", "Task 4", "D5"): not text a user sees (help, errors, warnings, startup and log lines), not code or build
  comments, not docstrings, not commit messages. Say what is true instead: what the code does, why, and the measured
  number that decided it.
- No tracked text says "the operator" (state the decision, or say "the owner") or links into the git-ignored
  `docs/superpowers`, `docs/probes` and `docs/private` folders. Docs read as documents for people: open with what the
  page covers, explain a term in a clause.

## Deciding and testing

- Decide from the evidence: once a log, error line or probe points to a cause, pick the fix and make it. Read the
  evidence (logs, error messages) yourself before running more tests.
- Verify a change with ONE targeted check sized to it: the test or run that would fail without the fix. No repeated
  rounds, sweeps or stress series unless that check fails. A one-line change gets one check.
- Stop when the work is merged or reported: stop your jobs, leave nothing queued.
- A performance change that binds on one model is carried to every supported and planned model where it applies:
  build it as a define in the shared kernel source (not a model-only copy), and in the same step either queue each
  other model's byte test and one timing, or note it in that model's plan with the measured
  numbers, or say in one line why it does not apply. Closed negatives are carried the same way.
- A change to a model's planner, scratch sizes or prompt walk is carried to every pass and mode it reaches
  (`--prefill-backend l0` / `l0-int8`, `--kv-cache bf16` / `int8`, one card / `tp`) in the same change, and
  the host-only plan test covers every such combination at the default and the largest context: a combination that
  refuses to start is a regression, even on an opt-in flag.
- A lossless prompt-pass speed-up is built for `--prefill-backend l0-int8` in the same change, and its byte or ids
  check runs under `l0-int8` too; where the int8 pass takes another kernel, one line says so. Lossy speed-ups go to
  `l0-int8` only.
- A verify row's bits do not depend on which list computes it (the plain step, 2..4, 5..8 or 16 rows, several
  requests' row lists): a kernel role gets one form at every row count, or none. docs/19-reproducibility.md lists the
  cases that hold only with `--deterministic`.
- One card and `tp` stay in step: a prompt-pass or decode feature built for one of them (chunk widths and their
  context cut-offs, overlap, prefix cache hooks, buffer sizing) is built for the other in the same change, unless one
  line with a measured number says why it does not apply there.

## README

- README.md is for people: current numbers and how to run. Every number cell in its tables is one plain figure with
  its size label (e.g. "(32k, int8)"); spreads and per-request detail belong in docs/benchmarks.md.
- In README.md and docs/, a paragraph, bullet or table cell that ends in a command, flag or path carries no full stop
  after it: a copied command must not pick up the dot.

## Git

- Commits are signed and carry no trailers (no Signed-off-by, Co-authored-by or similar):
  `git -c gpg.program=$(brew --prefix)/bin/gpg commit -S -m "..."`.
- Never push. Never `git checkout --`, `git restore`, `git reset --hard` or a bare `git stash`.
- Worktrees live under `.claude/worktrees/<name>` of the repo they belong to, never beside the repos. Experiments
  (probes, A/B arms, anything that may be rejected) are detached worktrees (`git worktree add --detach`), merged with
  `git merge <commit>` and dropped with `git worktree remove`; a named branch only for work that will be merged, and
  `git branch -d` once it is. Remove a worktree as soon as its work is merged or rejected with its numbers recorded.
- Agents work in their own worktree under `.claude/worktrees/<branch>`, never in the main checkout.
