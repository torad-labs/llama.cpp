# Llama Chat

These rules supplement [the repository guide](../../../AGENTS.md) for the client bundled with llama-server.

- Import tokens, fonts and base components from Llama UI (`ui/lib/ui`, `@ggml-org/llama-ui/ui/<name>`), never copy them. For visual work use [DESIGN.md](DESIGN.md). CSS wins: regenerate colors, typography and rounded tokens with `npm run design:tokens` and update affected prose. Brand assets live in [llama-brand](https://github.com/ggml-org/llama-brand).
- Follow the nearest component conventions, e.g. [app components](src/lib/components/app/SKILL.md). Library stories stay in `ui/lib/ui/tests/stories` under `Llama UI/...`; reuse `$llama-ui-stories/...` helpers. Mirror Chat components in `tests/stories/<area>`, including chat subfolders, titled `Llama Chat/<Area>/<Component>`. Put `<Component>.a11y.stories.svelte` alongside under `.../<Component>/Accessibility`.
- Only bump package versions for requested [releases](../../README.md#releases). Keep Chat and `alias/package.json` in sync. Upstream CI publishes new Chat and UI versions on `master`; that is not a fork release instruction.

## Markdown and Svelte

Prose with live components belongs in mdsvex `.svx` pages. Import separate `.svelte` files for logic, styles and examples. Use a typography wrapper and a fullscreen story like `introduction/Introduction.stories.svelte`. MDX is for plain Markdown, not Svelte.

Chat currently uses mdsvex 0.12.7 only in Storybook. Keep new pages compatible with 1.0 (llama-brand uses 1.0.0-next.3); pin an exact next version when migrating Storybook. Don't add another renderer.

Messages, live preview and Notebook share `MarkdownContent`. Before replacing its internals with streaming `@mdsvex/render`, preserve its API and verify GFM, math, Mermaid, safe HTML, file badges, code actions, bundle size and streaming performance.
