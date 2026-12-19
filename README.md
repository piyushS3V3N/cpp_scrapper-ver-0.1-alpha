# `cscrape` — High-Throughput C++20 Web & Document Intelligence Engine
[![CMake](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml/badge.svg)](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml)

A modern C++20 web scraping, local PDF/HTML filing ingestion, GPU-accelerated deduplication, and structured document intelligence pipeline. It fetches web pages concurrently with `libcurl`, parses HTML, plain text/Markdown, and compressed PDFs (`FlateDecode` via `zlib`) into semantic chunks, pre-filters chunks in C++ before LLM inference, enforces verbatim source citations, detects quarter-over-quarter changes directly across folders or JSON snapshots, and exports CSV, native multi-sheet `.xlsx` workbooks, JSONL, and ANSI Markdown reports.

## Quick Start (Zero-Ceremony CLI)

```bash
# Guided interactive mode (prompts for search, local analysis, or A-vs-B comparison)
./build/cscrape

# Check Metal GPU, zlib PDF support, VADER cache & LLM endpoints
./build/cscrape --doctor

# Smart positional args: files/folders and URLs are auto-detected (no --filing/--url needed)
./build/cscrape data/sample/q2_2026
./build/cscrape https://example.com/filing.pdf --export /tmp/filing_out

# One-command period comparison & full export bundle (.csv, _alerts.csv, .xlsx, .md, .jsonl, .snapshot.json)
./build/cscrape data/sample/q2_2026 --vs data/sample/q1_2026 --preset regulatory --export /tmp/q2_report

# Save preferred LLM / filter defaults once (~/.config/cscrape/config)
./build/cscrape --init-config
```

## Features

- **Smart Positional Auto-Detection & Guided Mode (`-i` / `--interactive`)**: Pass local files, directories, `https://...` URLs, or search terms directly without verbose flags; or launch `./build/cscrape` in a terminal for a guided setup wizard that prints the reusable CLI equivalent.
- **One-Command Corpus Comparison (`--vs <path>`)**: Compare current documents directly against a prior directory, file, or saved `.json` snapshot without a manual two-step snapshot workflow.
- **One-Shot Multi-Format Export (`--export <prefix|dir>`)**: Writes `.csv` findings, `_alerts.csv` change alerts, native 3-sheet OpenXML `.xlsx` (`Findings`, `Change Alerts`, `Sources & Stats`), `.md`, `.jsonl`, and `.snapshot.json` in a single flag (individual flags always override).
- **Domain Filter Presets (`--preset`)**: Built-in C++ pre-filter patterns (`regulatory`, `financial`, `risk`, `tech`) alongside custom `--filter` regexes to cut LLM prompt tokens and isolate high-signal clauses before inference.
- **Persistent Config & Environment Readiness (`--doctor`, `--init-config`)**: Load defaults automatically from `~/.config/cscrape/config` and `./.cscraperc` (disable with `--no-config`), and verify GPU, `zlib` PDF decompression, VADER lexicon cache, and LLM endpoints in one check.
- **Concurrent Web & Compressed PDF Ingestion**: Bounded worker pool over RAII `libcurl` handles, `libxml2` DOM/table cleanup, plain-text/Markdown title & date extraction, and in-process `FlateDecode` PDF text extraction.
- **Verbatim Citation Verifier Gate & Apple Silicon Metal GPU (`mlx`)**: Validates every LLM-extracted `verbatim_quote` against ingested source text in C++, computes GPU L2-normalized similarity/dedup on Apple Silicon (`libmlx`), and scores VADER sentiment locally.

## Repository Layout

```text
├── CMakeLists.txt
├── Formula/cscrape.rb                # Homebrew formula for macOS arm64
├── src/
│   ├── app/                          # CLI entry point, subcommands, presets, wizard & --doctor
│   ├── common/                       # SHA-256, SQLite RAII, document loader, JSON & JSONL
│   ├── ui/                           # ANSI & raw Markdown terminal renderer
│   ├── html_parsing/                 # libxml2 DOM/table cleaning & text metadata extraction
│   ├── web_scraping/                 # Concurrent libcurl worker pool & search clients
│   ├── sentiment_analysis/           # Cached VADER lexicon sentiment scorer
│   ├── pattern_analysis/             # Entity, metric, and takeaway extraction
│   ├── metal_ml/                     # Apple MLX Metal GPU embeddings & CPU fallback
│   ├── metal_batch/                  # Persistent KV buffer pool & HTTP prefix-caching session
│   ├── llm_backend/                  # mlx-lm / llama-server / Ollama / OpenAI HTTP & CLI client
│   ├── intel/                        # PDF parser, chunker, verifier, CSV/XLSX & diffs
│   ├── prefilter/                    # Deterministic TF-IDF + regulatory section filter
│   ├── chain/                        # SQLite version chain tracker & >2-sigma anomaly detector
│   ├── impact/                       # SQLite FTS5 cross-document impact propagation graph
│   ├── provenance/                   # Citation chain-of-custody & STALE re-verification
│   └── batch/                        # Parallel CPU + serialized Metal batch pipeline orchestrator
├── data/
│   ├── sample/                       # Synthetic multi-period regulatory sample dataset
│   └── real/                         # Real SEC / Federal Register test filings & baseline
└── tests/
    ├── CMakeLists.txt
    └── test_main.cpp                 # GoogleTest unit & integration suite
```

## Subcommands

```bash
cscrape chain track <url_or_dir> [--interval weekly] [--versions N]
cscrape impact <new_doc.pdf> --corpus ./circulars/ [--output ./out_dir]
cscrape prefilter <doc.pdf> --sectors "NBFC,Payments" [--profile ./profile.json] [--top-k 5]
cscrape verify --provenance <report.jsonl> [--corpus ./circulars/] [--output provenance_audit.jsonl]
cscrape batch --source ./inbox/ [--corpus ./circulars/] [--sectors "NBFC"] [--output ./reports/]
cscrape bench-kv [--docs 30]
```

## Prerequisites

### macOS (Homebrew)

```bash
brew install cmake curl libxml2 zlib sqlite pkgconf mlx mlx-lm
```

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y cmake g++ libcurl4-openssl-dev libxml2-dev zlib1g-dev libsqlite3-dev pkg-config
```

## Building & Testing

```bash
# Release build (optimized, no sanitizer runtime dependencies)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Debug build with ASan + UBSan
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug -DENABLE_SANITIZERS=ON
cmake --build build-debug -j
```

## Full CLI Reference

### General, Config & Diagnostic Options
- `-i, --interactive`: Launch guided interactive setup wizard (auto-starts when run with no args on a TTY)
- `--doctor`: Verify Apple Metal/MLX, `zlib` PDF support, VADER cache, LLM server/CLI, and loaded config files
- `--init-config`: Create starter config at `~/.config/cscrape/config` (or `$XDG_CONFIG_HOME/cscrape/config`)
- `--no-config`: Skip reading `~/.config/cscrape/config` and `./.cscraperc`
- `-q, --query <text>`: Search query or focus topic (or pass positional words)
- `-n, --limit <count>` / `-j, --concurrency <n>` / `-t, --timeout <sec>`: Search limit (`10`), worker count (`6`), timeout (`15s`)
- `--rank-gpu` / `--dedup-threshold <x>` / `--gpu-info`: Metal GPU relevance ranking, duplicate cutoff (`0.85`), and device info

### Document Intelligence, Diffs & Exports
- `--extract`: Enable structured citation verification, pre-filtering & change tracking (auto-enabled by local files, `--vs`, `--export`, `--csv`, `--xlsx`)
- `--filing <path>` / `--url <url>`: Ingest local files/directories or direct URLs (also auto-detected positionally)
- `--vs <path>` / `--baseline <file.json>`: Compare current run against a prior folder, file, or `.json` snapshot
- `--preset <name>`: Expand built-in filter regex (`regulatory`, `financial`, `risk`, `tech`)
- `--filter <regex>` / `--max-chunks <n>` / `--chunk-chars <n>`: Custom C++ pre-filtering (`24` chunks, `1800` chars)
- `--export <prefix|dir>`: Export `.csv`, `_alerts.csv`, `.xlsx`, `.md`, `.jsonl`, and `.snapshot.json` bundle
- `--csv <file>` / `--alerts-csv <file>` / `--xlsx <file>` / `--save-snapshot <file>` / `--md` / `--md-out <file>` / `--jsonl` / `-o <file>`
- `--show-all` / `-v, --verbose` / `--no-color`: Terminal Markdown UI controls

### LLM Options
- `--llm <model>` / `--llm-provider <auto|mlx-server|mlx-cli|ollama|openai>` / `--llm-url <url>` / `--llm-max-tokens <n>`
- `--mlx-cli <bin>` / `--mlx-python <path>` / `--llm-api-key <key>`
