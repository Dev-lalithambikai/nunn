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

## Write the least code that works (Ponytail rules)

Adapted from Ponytail (github.com/dietrichgebert/ponytail, MIT licence). Before writing
code, climb this ladder and stop at the first rung that holds:

1. Does this need to exist at all?
2. Is it already in this codebase? (ask Graphify)
3. Does Nunn's standard library or a built-in do it?
4. Is there a native platform or OS feature?
5. Is there a dependency the project already has?
6. Can it be one line?
7. Only then write the minimum that works, plus one small test if it has logic.

Read the code a change touches before choosing a rung. Never cut validation, error
handling, security checks or accessibility: lazy, not negligent. Mark a deliberate
shortcut with a `shortcut:` comment, and end each summary with what was skipped or not
checked. Security work (the Lotus) always gets full tests, whatever the ladder says.

## Other rules

- Read README.md, docs/README.md (decisions) and docs/grammar.md before larger changes.
- Run the checks listed in README.md before pushing; never force-push.
- The design for current work is in the specification's Security section
  ("The Lotus security architecture" and "The zero-bloat AI engine inside the Lotus").
