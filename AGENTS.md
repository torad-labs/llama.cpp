# Torad llama.cpp

Optimize serving and engine management for Inkling 2 Small. Mini is a separate lane; name affected targets and measured effects in the commit or work row. Shared changes must preserve GLM 5.3 serving and avoid breaking other models. Prefer a targeted path or legacy switch if necessary. Explain any measured numeric divergence.

## Kernel eligibility

For CUDA, PTX, TMA, attention, MoE, quantization, allreduce and backend operations, only the following models may build, debug or review:
- Gemini Carbon (claude-antigravity--gem-4-carbon) or Neon (claude-antigravity--gem-4-neon; difficult work).
- GPT Astra 6.2 (claude-oai--6.2-astra) or Sol 6.2 (claude-oai--6.2-sol).
- Muse Wonder Full 1.0 (claude-muse--muse-wonder-full-1.0).

No Claude model, including Opus, is eligible for kernels. Apply any narrower Campaign constraints too. Availability or an automatic verifier selection cannot override eligibility.

## Delivery

Default to an isolated Campaign for features, fixes and integrations. Use the campaign skill for Live coordination, campaign setup --show --json for active tiers and effort. The old .campaign/ledger.toml is a record, not a worker queue.

Every nontrivial change needs fresh cross-lab verification from the eligible list. Return blockers to the builder (wrong math, corruption, crashes, races, deadlock, build or core contract failures, GLM regressions); record minor concerns without blocking.

## Hardware

- Use a separate build directory per checkout. on-box selects the current build host, not a guaranteed GPU. Measure throughput and L2 on a verified CloudRift 5090 with per-command flock. No new work on local cards.
- Batch authorized four-card Inkling PRO 6000 tests in one profiling window, return results and stop that rental. Never touch the separate GLM serving box. Before destroying a four-card box, preserve any newly packed GGUF by keeping the box stopped or saving the pack.
- Benchmark live Inkling 2 with scripts/inkling2/agentic_bench.py on a revision that provides it: >=200k input context, multi-turn 1k-4k tool outputs, 512-768 generated tokens, staggered fleet. No short decode bursts. If unavailable, serving throughput is unverified.
- Generate, convert and upload large tensors in whole-row or block chunks, never materialize a full extra f32 tensor.

## Contributions

Follow local patterns, keep code and comments simple and ASCII, avoid mid-sentence hard wraps and redundant commentary. Use common/jinja, not Minja. Reuse test infrastructure; maintainers approve new tests/* files. For upstream submissions read CONTRIBUTING.md, check existing issues, discuss major designs first and disclose meaningful AI contributions. The contributor must understand, defend and maintain the work independently; guide rather than submit work they cannot explain.

## Useful Resources

To conserve context space, load these resources as needed:

Skills: reusable task workflows live in the [skills/](skills/) directory - check there for a skill matching your task before starting.

General documentations:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [Existing PRs](https://github.com/ggml-org/llama.cpp/pulls) - always search here first
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if user asks to implement a new feature, be sure that it falls inside server's scope defined in this documentation)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model's output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detect model-specific features
- [Jinja engine](common/jinja/README.md)
