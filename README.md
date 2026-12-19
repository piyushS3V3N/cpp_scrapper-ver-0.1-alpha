# `cscrape` — C++20 Web & Document Intelligence CLI
[![CMake](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml/badge.svg)](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml)

`cscrape` is a high-throughput C++20 web scraping, local PDF/HTML document intelligence, and change-tracking CLI with optional Apple Metal GPU acceleration (`mlx`), SQLite FTS5 indexing, verbatim citation verification, and multi-format export (`Markdown`, `JSONL`, `CSV`, and native `.xlsx`).

> **Looking for detailed examples and recipes?** Read the full step-by-step **[How-To & Usage Guide (`USAGE.md`)](USAGE.md)**.

---

## Quick Start

```bash
# 1. Interactive wizard (prompts for search, local analysis, or A-vs-B comparison)
./build/cscrape

# 2. Check environment (GPU/MLX, zlib PDF support, VADER cache, LLM endpoints)
./build/cscrape --doctor

# 3. Web search + sentiment + GPU relevance ranking
./build/cscrape "apple mlx metal" --rank-gpu

# 4. Analyze local PDF/HTML/TXT filings (auto-detected positionally)
./build/cscrape data/sample/q2_2026 --preset regulatory

# 5. Compare two periods in one command & export CSV, Excel, Markdown, JSONL & Snapshot
./build/cscrape data/sample/q2_2026 --vs data/sample/q1_2026 --export /tmp/q2_report
```

---

## Key Capabilities

- **Zero-Ceremony CLI**: Auto-detects local files/folders (`--filing`) and HTTP URLs (`--url`) positionally, offers `--vs` one-command diffs, `--export` multi-format bundles, built-in `--preset` filters (`regulatory`, `financial`, `risk`, `tech`), `~/.config/cscrape/config` defaults, and an interactive setup wizard (`-i`).
- **Temporal Chain Tracking (`cscrape chain track`)**: Archives SHA-256 deduplicated document versions in `.cscrape/chain.db` + `.cscrape/corpus/`, diffs `v_{n-1} -> v_n`, classifies metric trajectories, and flags `>2σ` or direction-reversal anomalies.
- **Cross-Document Impact Propagation (`cscrape impact`)**: Indexes a corpus in `.cscrape/corpus.db` (SQLite FTS5) and maps circular/section overlaps, shared defined terms, and conflicting numeric thresholds into `impact_graph.json` and `impact_report.md`.
- **Deterministic Relevance Prefilter (`cscrape prefilter`)**: Splits documents by section numbering (`1.1`, `3.2(b)`, `Annexure A`, `Part II`) and ranks sections using pure C++ TF-IDF cosine similarity, sector trigger regexes, and numeric relevance with zero LLM calls.
- **Citation Provenance & Stale Audit (`cscrape verify --provenance`)**: Records `page`, `paragraph`, `char_offset`, `sha256` hash, timestamp, and confidence for every claim; re-verifies existing JSONL reports and flags modified sources as `STALE`.
- **Batch Pipeline & KV Pooling (`cscrape batch`, `cscrape bench-kv`)**: Runs parallel CPU extraction/prefiltering, single-context persistent KV buffer pooling & HTTP prompt-prefix reuse, corrupt-PDF error isolation (`errors.jsonl`), and Excel/JSONL/Markdown export.

---

## Subcommands Cheat Sheet

| Command | Purpose |
| --- | --- |
| `cscrape [options] <query\|path\|url>` | Web search, URL/filing extraction, `--vs` diffing, and `--export` bundles |
| `cscrape chain track <url_or_dir>` | Multi-version SQLite tracking, pairwise diffs, trend & anomaly detection |
| `cscrape impact <new_doc> --corpus <dir>` | FTS5 corpus indexing + dependency/contradiction graph generation |
| `cscrape prefilter <doc> --sectors ...` | Pure-C++ section splitting & TF-IDF/regex top-K filtering (no LLM) |
| `cscrape verify --provenance <jsonl>` | Chain-of-custody verification & `STALE` source audit |
| `cscrape batch --source <dir>` | Parallel + Metal batch orchestration with `.xlsx` / `.jsonl` / `.md` output |
| `cscrape bench-kv [--docs 30]` | Benchmark KV-cache buffer pool & prefix reuse memory ratio |

See **[USAGE.md](USAGE.md)** for full flags, JSON profile schemas, LLM setup (`mlx-lm`, `llama-server`, `ollama`), and config options.

---

## Prerequisites & Building

### macOS (Homebrew)

```bash
brew install cmake curl libxml2 zlib sqlite pkgconf mlx mlx-lm
```

Or install directly from the included formula:

```bash
brew install --HEAD ./Formula/cscrape.rb
```

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y cmake g++ libcurl4-openssl-dev libxml2-dev zlib1g-dev libsqlite3-dev pkg-config
```

### Build & Run Tests

```bash
# Optimized Release build (no sanitizer runtime dependencies)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Debug build with Address + UndefinedBehavior Sanitizers
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug -DENABLE_SANITIZERS=ON
cmake --build build-debug -j

# Generate Doxygen HTML documentation (outputs to docs/api/index.html)
doxygen Doxyfile
# or via CMake: cmake --build build --target docs
```

---

## Repository Layout

```text
├── CMakeLists.txt
├── Doxyfile                          # Doxygen configuration outputting to docs/api/
├── USAGE.md                          # Complete how-to workflows, recipes & CLI reference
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
