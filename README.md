# `cscrape` — High-Throughput C++20 Web & Document Intelligence Engine
[![CMake](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml/badge.svg)](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml)

A modern C++20 web scraping, local PDF/HTML filing ingestion, GPU-accelerated deduplication, and structured document intelligence pipeline. It fetches web pages concurrently with `libcurl`, parses HTML and compressed PDFs (`FlateDecode` via `zlib`) into semantic chunks, pre-filters chunks in C++ before LLM inference, enforces verbatim source citations, detects quarter-over-quarter changes against JSON baselines, and exports CSV, native multi-sheet `.xlsx` workbooks, JSONL, and ANSI Markdown reports.

## Features

- **Concurrent Web & Direct Document Fetching**: Bounded worker pool over RAII-managed `libcurl` handles (`--url` for direct HTML/PDF links, plus multi-engine web search across DuckDuckGo HTML/Lite and Bing RSS).
- **Local Filing & Compressed PDF Ingestion (`--filing`)**: Recursively ingests local `.pdf`, `.html`, `.txt`, and `.md` documents, decoding uncompressed and `FlateDecode` PDF text streams directly in C++ without external Python PDF dependencies.
- **C++ Regex/Keyword Chunk Pre-Filtering (`--filter`, `--max-chunks`)**: Chunks large filings (~1,800 chars with heading context), deduplicates overlapping passages, and filters by user or domain keywords before invoking any LLM—reducing prompt tokens and avoiding context-window overflows.
- **Verbatim Citation & Verifier Gate (`--extract`)**: Prompts LLMs (`mlx-lm`, `ollama`, or OpenAI-compatible servers) to return strict JSON findings anchored by exact verbatim quotes, document titles, dates, and URLs/paths, then validates and recovers quotes directly against the ingested source chunks.
- **Temporal Change-Detection Alerts (`--baseline`, `--save-snapshot`)**: Computes structural snapshots and detects added, removed, or modified regulatory thresholds, tables, and rules across periods.
- **Multi-Format Export (`--csv`, `--xlsx`, `--jsonl`, `--md`)**: Outputs RFC-4180 CSV, native 3-sheet OpenXML `.xlsx` workbooks (`Findings`, `Alerts`, `Sources`), ML-ready JSONL, and terminal/raw Markdown tables.
- **Apple Silicon Metal GPU (`mlx`) & VADER Sentiment**: Uses `libmlx` on Apple Silicon for L2-normalized embedding similarity and near-duplicate suppression, plus cached VADER sentiment scoring (`vader_lexicon.txt`).

## Repository Layout

```text
├── CMakeLists.txt
├── src/
│   ├── app/main.cpp                  # CLI entry point & pipeline orchestration
│   ├── common/                       # Minimal JSON parser & JSONL exporter
│   ├── ui/                           # ANSI & raw Markdown terminal renderer
│   ├── html_parsing/                 # libxml2 DOM cleaning & metadata extraction
│   ├── web_scraping/                 # Concurrent libcurl worker pool & search clients
│   ├── sentiment_analysis/           # Cached VADER lexicon sentiment scorer
│   ├── pattern_analysis/             # Entity, metric, and takeaway extraction
│   ├── metal_ml/                     # Apple MLX Metal GPU embeddings & CPU fallback
│   ├── llm_backend/                  # mlx-lm / Ollama / OpenAI HTTP & CLI client
│   └── intel/                        # PDF parser, chunker, verifier, CSV/XLSX & diffs
├── data/
│   ├── sample/                       # Synthetic multi-period regulatory sample dataset
│   └── real/                         # Real SEC / Federal Register test filings & baseline
└── tests/
    ├── CMakeLists.txt
    └── test_main.cpp                 # GoogleTest unit & integration suite
```

## Prerequisites

### macOS (Homebrew)

```bash
brew install cmake curl libxml2 zlib pkgconf mlx mlx-lm
```

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y cmake g++ libcurl4-openssl-dev libxml2-dev zlib1g-dev pkg-config
```

## Building & Testing

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Usage

```bash
./build/cscrape [options] [query]
```

### General & Search Options
- `-q, --query <text>`: Search query (or pass as positional argument)
- `-n, --limit <count>`: Maximum search results to fetch (default: `10`)
- `-j, --concurrency <n>`: Concurrent HTTP workers (default: `6`)
- `-t, --timeout <sec>`: Per-request timeout in seconds (default: `15`)
- `--lexicon <path>`: Custom path to VADER lexicon file or cache location
- `--rank-gpu`: Re-rank results by Metal GPU query relevance
- `--dedup-threshold <x>`: Near-duplicate cosine similarity threshold `[0..1]` (default: `0.85`)
- `--gpu-info`: Print Apple Metal / MLX GPU device info and exit
- `--md` / `--md-out <file.md>`: Emit or save raw Markdown report
- `--show-all` / `-v, --verbose` / `--no-color`: Control terminal Markdown UI verbosity and ANSI colors
- `--jsonl` / `-o, --out <file.jsonl>`: Emit or save ML-ready JSONL records

### Document Intelligence, Filing & Export Options
- `--extract`: Enable structured citation, verbatim quote verification & change-tracking mode
- `--filing <path>`: Ingest local PDF/HTML/TXT/MD filing or directory (repeatable)
- `--url <url>`: Fetch direct document URL or PDF (repeatable)
- `--search`: Also run web search when `--filing` or `--url` is provided
- `--filter <regex>`: Pre-filter filing chunks by keyword/regex (repeatable)
- `--max-chunks <n>`: Max pre-filtered chunks sent to LLM (default: `24`)
- `--chunk-chars <n>`: Target chunk size in chars (default: `1800`)
- `--csv <file.csv>`: Export structured findings table to CSV
- `--xlsx <file.xlsx>`: Export multi-sheet Excel workbook (`Findings`, `Alerts`, `Sources`)
- `--baseline <file.json>`: Compare against prior snapshot for change-detection alerts
- `--save-snapshot <file>`: Save current snapshot JSON for future diffs

### LLM Options
- `--llm <model>`: Model identifier (e.g., `mlx-community/Qwen2.5-3B-Instruct-4bit`)
- `--llm-url <url>`: Override LLM endpoint URL (default: `http://127.0.0.1:8080/v1/chat/completions`)
- `--llm-provider <p>`: Backend mode: `auto`, `mlx-server`, `mlx-cli`, `ollama`, or `openai`
- `--llm-max-tokens <n>`: Max generation tokens (default: `650`)
- `--mlx-cli <bin>` / `--mlx-python <path>` / `--llm-api-key <key>`: Override `mlx_lm.generate` path or API key

## Examples

```bash
# 1. Inspect Apple Silicon Metal / MLX device info
./build/cscrape --gpu-info

# 2. Run structured offline filing diff & export CSV + Excel on included sample filings
./build/cscrape --extract --filing data/sample/q1_filings --save-snapshot /tmp/q1_snap.json \
  --filter "loss ratio|solvency|cyber"
./build/cscrape --extract --filing data/sample/q2_filings --baseline /tmp/q1_snap.json \
  --csv /tmp/findings.csv --xlsx /tmp/report.xlsx

# 3. Run real-data SEC / Federal Register comparison with local MLX LLM
./build/cscrape --extract --filing data/real/2026_current \
  --baseline data/real/baseline_2025.json \
  --llm-provider mlx-cli --llm mlx-community/Qwen2.5-3B-Instruct-4bit \
  --csv /tmp/real_findings.csv --xlsx /tmp/real_report.xlsx

# 4. Web search + Metal GPU ranking + JSONL export
./build/cscrape --limit 8 --rank-gpu --out /tmp/results.jsonl "apple mlx metal"
```
