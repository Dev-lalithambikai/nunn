# Working on this repository (Nunn and AIOS)

## Use Graphify first, to save tokens (founder's rule, 3 Dec 2026)

This repository is indexed by Graphify (repository `Dev-lalithambikai/nunn`). For any
question about the code structure or the OS architecture, ask Graphify before reading
files:

- where something is defined → `graphify_find`
- how something works, or where a behaviour lives → `query_graph`
- who calls a function → `graphify_callers`; a symbol and its neighbours → `graphify_node`
- what a change would affect → `graphify_impact`
- which tests cover something → `graphify_tests_for`
- a file's imports and dependents → `graphify_file_neighbors`

Then read only the lines you need (with offsets), never whole large files. If a Graphify
result's commitSha differs from `git rev-parse HEAD`, re-read just the files changed since
that commit. Use grep only for literal strings, config values and files Graphify does not
index (on the free plan only README.md is indexed among documents).

## Other rules

- Read README.md, docs/README.md (decisions) and docs/grammar.md before larger changes.
- Run the checks listed in README.md before pushing; never force-push.
- The design for current work is in the specification's Security section
  ("The Lotus security architecture" and "The zero-bloat AI engine inside the Lotus").
