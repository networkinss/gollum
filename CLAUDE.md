# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in this repository.

## What this is

Gollum is a standalone Go library: a multi-backend LLM inference abstraction (`Backend` interface) over Ollama's HTTP API and embedded llama.cpp inference via `llama-go` (networkinss fork of `liminalpurple/llama-go`). It was extracted on 2026-09-17 from two consumer projects — **edith** (Edithor, at `libs/gollum/`) and **agippy** — where it had lived as copy-pasted, unversioned source. Both consumers will move to `go get github.com/networkinss/gollum` once this repo is tagged; until then this repo is the source of truth and the copies in edith/agippy are stale forks that should not diverge further.

## Licence

Apache License 2.0 **plus** an appended, non-negotiable field-of-use restriction (military/paramilitary use, weapons systems, government mass-surveillance, intelligence-agency use) — see `LICENSE`. This is deliberate and not up for relaxation without the licensor's (Oliver Glas's) explicit sign-off: see `LICENSING.md` for the full rationale, the licences considered and rejected (SUL, PolyForm/Caldun-style), and the accepted cost (this is not OSI-approved and most SCA/licence-scanner tooling will flag it as "custom", not as recognised `Apache-2.0`).

Practical implications for anyone touching this repo:
- Don't silently drop the restriction section when reformatting `LICENSE`, and don't add an `SPDX-License-Identifier: Apache-2.0` header to source files without the addendum noted alongside it (there's no registered SPDX id for the addendum itself — see `LICENSING.md`'s checklist).
- `NOTICE` carries third-party attribution for `llama-go` and `llama.cpp` (both MIT). Keep it in sync if a new dependency behind `-tags llm` is added.

## Build tags

- Default build (no tags): pure-Go Ollama backend only, zero CGO. `backend_noembedded.go` provides a stub `newEmbeddedBackend` returning `ErrNotCompiled`.
- `-tags llm`: enables `backend_embedded.go`'s real CGO binding to llama-go, requiring `third_party/llama-go/libbinding.a` to exist first.

**`go build` without `-tags llm` must always work with `third_party/` absent** — this is the whole point of the tag split, and CI for the default build must never depend on running `build-llm.sh`.

## The llama-go pin

`build-llm.sh` clones **the networkinss fork** `github.com/networkinss/llama-go` at a pinned short commit (`LLAMA_PIN`, currently `5ad4540`, 2026-12-06: upstream `fe7f9f5` plus one commit that changes the module path; requires Go 1.27.4) into the gitignored `third_party/llama-go`, then builds `libbinding.a`. Why a fork: upstream (`liminalpurple/llama-go`, formerly `tcpipuk/llama-go`, itself a fork of the dead `go-skynet/go-llama.cpp`) rewrote its history and the earlier pins `b8a6878` and `53d622f` vanished (found 2026-12-06), so nobody could rebuild `-tags llm`. The fork carries the module path `github.com/networkinss/llama-go` so that `go.mod`'s `require` resolves against the fork, never upstream; its `FORK.md` describes how to sync (merge upstream `main`, re-run the module-path replacement on `go.mod` and `*.go`). `go.mod`'s `require github.com/networkinss/llama-go` line (pseudo-version `v0.0.0-20261206101248-5ad45405866d`) and the local `replace ... => ./third_party/llama-go` must resolve to **that same commit**. A `require` pseudo-version that doesn't match `LLAMA_PIN` is a latent bug: the local `replace` hides it, but anyone who forks this repo, edits `go.mod`, or uses `-tags llm` without running `build-llm.sh` first gets the wrong commit, because `go mod tidy` without `third_party/` resolves `require` from the module proxy. If you bump `LLAMA_PIN`, update the `require` pseudo-version in the same change (`v0.0.0-yyyymmddhhmmss-<12-hex-hash>`, UTC commit time from `TZ=UTC git log -1 --format=%cd --date=format-local:%Y%m%d%H%M%S <commit>`), and check the Go version in llama-go's `go.mod` at the new commit. Static linkage is the default since llama-go's 2026-05-03 commits; older commits link dynamically and the binary won't start (check with `ldd`).

## Consumers

Both consumers use the real module, no vendored copy (status 2026-12-06): **edith** requires `gollum v0.5.0` (vendored `libs/gollum/` deleted 2026-09-17), **agippy** requires `gollum v0.5.0` with llama-go at `libs/llama-go`. Each keeps its own llama-go `replace` and `build-llm.sh` for the local CGO build. Both still point at `tcpipuk/llama-go` and have to move to v0.6.0 and the `networkinss/llama-go` fork (handovers: `handover-to/archive/gollum/2026-12-06-llama-go-pin-unreachable.md`, `handover-to/edithor/2026-12-06-gollum-v0.6.0-llama-go-fork.md` in the meta repo).

The practical consequence: **a change in this repo does not reach edith until it is pushed and tagged.** There is no `replace` bridging them any more, so "it works locally" means the local checkout, not the consumer. Bump the tag and the consumer's `require` in the same change, or the consumer silently keeps the old behaviour.

## Interface stability

`Backend` (`Name()`, `Analyze(ctx, systemPrompt, userPrompt) (string, error)`, `Available()`, `Close()`) is the only public contract consumers depend on today. `backend_embedded.go`'s `Analyze` currently **discards its `context.Context` parameter** — cancellation is not honoured on the embedded backend. A `StreamingBackend` (`Backend` plus `AnalyzeStream(ctx, systemPrompt, userPrompt, onToken func(string) bool) error`) is planned as an additive interface for edith's Pro AI feature; land and freeze its shape here, in this repo, before the first tag — don't let it get designed ad hoc in a consumer.

## Capability interfaces

`Backend` is the published contract and must not grow methods or change
signatures — third parties implement it. Capabilities are added as **additive
interfaces** that callers type-assert to:

- `StreamingBackend` — `AnalyzeStream`, tokens as they are produced.
- `OptionedBackend` — `AnalyzeWithOptions` / `AnalyzeStreamWithOptions`, taking
  a `GenerateOptions` whose zero value means "use the configured values".

Both built-in backends implement both, enforced by `var _ OptionedBackend =
(*ollamaBackend)(nil)` style assertions in `gollum.go` and `backend_embedded.go`
(the embedded one has to live in the tagged file, since the type only exists
behind `-tags llm`). Those assertions matter more than they look: a backend
that quietly stopped implementing a capability would fall back to
configured-only behaviour at runtime with no error, so per-request options
would be silently ignored rather than refused.

When adding a capability, follow the same shape and add the assertions in the
same change.

## Testing

```bash
go test ./...              # default build, Ollama backend only
export LIBRARY_PATH=$PWD/third_party/llama-go C_INCLUDE_PATH=$PWD/third_party/llama-go
go test -tags llm ./...    # needs ./build-llm.sh run first and the export above
```

llama-go has no `-L` in its cgo flags; without `LIBRARY_PATH` the link fails with `cannot find -lbinding` (and `-lllama`, `-lggml`, ...). `build-llm.sh` builds with `-DLLAMA_OPENSSL=OFF`; without it, llama.cpp links cpp-httplib against OpenSSL whenever `libssl-dev` is installed, and the Go link fails with undefined `SSL_*` symbols because llama-go doesn't link `-lssl -lcrypto`.

No test suite depends on a real Ollama server or real GGUF model being present — keep it that way; mock/stub the HTTP and CGO boundaries rather than requiring external services in CI.
