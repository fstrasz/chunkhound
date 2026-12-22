Watchdog now checks a path where the event happened before resolving it. The native ignore matcher decides whether to queue the target and which directories realtime walks can skip. Watchman keeps logical paths for its explicit Windows junction scopes.

## Why

An npm local dependency can put a link under `node_modules/` whose target is outside the project. Resolving first hid the excluded directory from the filter. The store then rejected paths it couldn't put under the project root. An excluded burst also paid for resolving paths that should have stopped at the filter.

## Event and walk behavior

1. Watchdog checks files, each side of a file move and created directories by their absolute in-tree spelling. If that check rejects a write, the handler never resolves its target. Status accounting keeps in-tree spellings. Admitted writes go to the resolved path only if it stays under the root and a changed target passes the applicable ignore and include rules.
2. File deletes skip the target policy. For a file delete, including the source side of a file move, watchdog resolves the parent and preserves the deleted name so a replacement symlink cannot redirect cleanup. A file delete that fails the normal filter can still pass if the database holds that path, also when the ignore engine is unavailable. Directory deletes still resolve the full path. That lookup may normalize paths too. If a link has replaced a deleted directory, deletes for it and for files inside it can still reach the link's target, as on main.
3. Watchdog rejects a target outside the root because it cannot store the resolved path there. Watchman subscribes to junction scopes explicitly and keeps the logical name under the requested root. This difference is intentional. New-directory expansion skips junctions encountered during a walk on either backend.
4. Polling uses one resolved root for filtering and walking. The native walk skips excluded directories, symlinks and Windows mount-point junctions. Other reparse points are not excluded just for being reparse points. Only regular files consume the polling budget of 5,000, before file filtering. If the ignore filter fails before or during a walk, polling reports the error, queues no deletes and keeps its known files. After a walk that stops at the budget, polling keeps known files it did not reach if they are still regular files, not behind a link, and pass the filter. On main, both cases can delete rows of files that still exist. Startup and polling omit file aliases. A watchdog write through an included alias can refresh the included real file without adding an alias row.

## Native matcher rules

1. The Rust changes are part of this PR: these rules came with merge `8d125561`, and the target checks, realtime walk and probe cache with `e0d3b0e4`. Workspace config excludes apply across repository boundaries. Python mode also checks config relative to the governing repository. Before pruning on that local config or on a libgit2-mode Git ignore rule, the matcher checks for nested repositories that can admit their own files. Python mode still lets a Git-ignored ancestor hide a repository below it.
2. A directory match means the whole subtree can be skipped. For example, config `**/dist/**` makes `dist` prunable even though Git can leave the directory node itself unmatched. With no config negations, a non-comment contents glob ending in `/**` adds an anchored directory rule when the directory prefix is nonempty. Bare `/**` keeps only its original rule. Git ignore files do not get this rewrite.
3. Startup and realtime walks reuse nested-repository probe results within each traversal. They skip workspace exclusions while probing and discard the results after the walk. Standalone matcher calls keep no subtree cache.

## Files changed against main

1. `src/ignore_matcher/matcher.rs` implements the rules, target checks, subtree probes and realtime walk. `src/ignore_matcher/py.rs` exposes them to Python. `src/lib.rs` shares probe results across startup workers and skips junctions. `Cargo.toml` and `Cargo.lock` add the Windows-only `junction` crate for the mount-point tag check.
2. `chunkhound/core/utils/path_utils.py` supplies lexical paths. `chunkhound/services/realtime/events.py` orders admission and queueing. `chunkhound/services/realtime/adapters/watchman.py` skips target checks for deletes. `chunkhound/services/realtime/pipeline.py` uses the native walk and, with `chunkhound/services/realtime/service.py`, keeps status paths lexical.
3. `chunkhound/services/realtime_path_filter.py` connects inclusion and ignore rules to the native APIs. `chunkhound/utils/rust_ignore_matcher.py` wraps those APIs. `chunkhound/utils/file_patterns.py` exposes include matching on an already relative path. `chunkhound/watchman/scope.py` and `chunkhound/watchman/session.py` use the shared lexical path helper.
4. `tests/realtime/test_filter_consistency_realtime_cleanup.py` covers event paths, polling, cleanup and Git comparisons. `tests/ignore/test_cross_path_consistency.py` covers nested repositories. `tests/ignore/test_pathspec_contract.py` describes the pruning contract. `.github/workflows/ci.yml` pins the pathspec 1.x job to 1.1.1. `CHANGELOG.md` records the behavior.

## Branch

#481 is in main (`ff8e70a1`). The branch merges upstream main rather than rebasing, so it is never force-pushed, and the squash merge leaves one commit on main.

## Verification

Upstream CI passed on `e0d3b0e4`, including the Windows test shards, Watchman validation on Windows and `rust-checks` on Windows. On `33f761c6`, which contains main at `8c165a67` (7.0.0), a Linux run of the full suite had 6,774 passes, 263 skips, 11 expected failures and 25 failures. The same 25 tests fail on main on the same machine. All 14 tests in `tests/test_smoke.py` pass. Ruff and mypy report the same number of diagnostics as before the review fixes. Rust format and Clippy passed, and the Rust tests had 215 passes and 1 ignored. The Windows junction branch of the new walk test has not been run yet.

🤖 Generated with [Claude Code](https://claude.com/claude-code), reviewed by FStrasz