# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.6](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.3.5...genai-agents-v0.3.6) - 2026-12-28

### Other

- *(deps)* Update rust patch updates
- *(deps)* Update pre-1.0 Rust updates
- *(deps)* Update Rust crate tokio to 1.55.0
- *(deps)* Update pre-1.0 Rust updates
- *(deps)* Update rust patch updates

## [0.3.5](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.3.4...genai-agents-v0.3.5) - 2026-12-20

### Other

- *(deps)* Update Rust crate tokio to 1.54.2
- *(deps)* Update Rust crate serde_json to v1.0.157
- *(deps)* Update rust patch updates
- *(deps)* Update pre-1.0 Rust updates
- *(deps)* Update rust patch updates

## [0.3.4](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.3.3...genai-agents-v0.3.4) - 2026-11-20

### Fixed

- replace retired OpenAI models with gpt-5.4-mini

## [0.3.3](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.3.2...genai-agents-v0.3.3) - 2026-11-19

### Other

- *(deps)* gloo-timers 0.4, syn 3, rusqlite 0.43

## [0.3.2](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.3.1...genai-agents-v0.3.2) - 2026-11-18

### Fixed

- *(skills)* AGENTS.md headings use / on every platform; deflake the trace test

## [0.3.1](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.3.0...genai-agents-v0.3.1) - 2026-11-17

### Fixed

- *(runner)* resume tells on_event the answers of the decided calls

## [0.3.0](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.2.0...genai-agents-v0.3.0) - 2026-11-15

### Added

- genai-agents-mcp: MCP servers' tools as genai-agents tools
- approvals, handoffs, agents as tools, sub-agents
- skills (SKILL.md) and instruction files (AGENTS.md)
- fallback models and credentials
- #[tool], a tool from an async function
- agents with instructions, context, hooks, guardrails and structured output
- [**breaking**] context management: compaction, pruning, input during a run, guards
- sessions, tracing spans and recorded runs

### Other

- release

## [0.2.0](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.1.0...genai-agents-v0.2.0) - 2026-11-14

### Added

- [**breaking**] item origins, request projections, Compat and the client's interceptors

### Other

- release

## [0.1.0](https://github.com/genai-rs/genai-agents/compare/genai-agents-v0.0.1...genai-agents-v0.1.0) - 2026-11-14

### Added

- *(genai-agents)* the provider-independent core

### Other

- release

## [0.0.1](https://github.com/genai-rs/genai-agents/releases/tag/genai-agents-v0.0.1) - 2026-11-14

### Other

- scaffold the genai-agents workspace
