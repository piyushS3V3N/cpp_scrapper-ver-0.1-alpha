# `cscrape` How-To & Usage Guide

A practical, task-oriented guide to installing, configuring, and running `cscrape` for web research, PDF/HTML filing intelligence, cross-period diffs, provenance audits, and batch processing.

---

## Table of Contents

1. [Installation & Build](#1-installation--build)
2. [First-Time Setup & Environment Check](#2-first-time-setup--environment-check)
3. [Common Workflows (By Use Case)](#3-common-workflows-by-use-case)
4. [Subcommands Deep Dive](#4-subcommands-deep-dive)
   - [`chain` — Temporal Version & Anomaly Tracking](#41-chain--temporal-version--anomaly-tracking)
   - [`impact` — Cross-Document Dependency & Conflict Analysis](#42-impact--cross-document-dependency--conflict-analysis)
   - [`prefilter` — Deterministic Section Relevance Filter](#43-prefilter--deterministic-section-relevance-filter)
   - [`verify` — Citation Chain-of-Custody & Stale Audit](#44-verify--citation-chain-of-custody--stale-audit)
   - [`batch` — End-to-End Multi-Document Pipeline](#45-batch--end-to-end-multi-document-pipeline)
   - [`bench-kv` — KV Buffer Pool Benchmark](#46-bench-kv--kv-buffer-pool-benchmark)
5. [Connecting a Local LLM (`mlx-lm`, `llama-server`, `ollama`)](#5-connecting-a-local-llm-mlx-lm-llama-server-ollama)
6. [Configuration File & Environment Variables](#6-configuration-file--environment-variables)
7. [Export Formats & Outputs](#7-export-formats--outputs)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Installation & Build

### Build from Source

```bash
# macOS dependencies
brew install cmake curl libxml2 zlib sqlite pkgconf mlx mlx-lm

# Ubuntu / Debian dependencies
# sudo apt update && sudo apt install -y cmake g++ libcurl4-openssl-dev libxml2-dev zlib1g-dev libsqlite3-dev pkg-config

# Release build (optimized, no sanitizer runtime dependencies)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Optional system install (places `cscrape` on your `PATH`):

```bash
cmake --install build
```

Or install on macOS arm64 via the included Homebrew formula:

```bash
brew install --HEAD ./Formula/cscrape.rb
```

---

## 2. First-Time Setup & Environment Check

Run `--doctor` to verify GPU/MLX status, PDF `FlateDecode` support (`zlib`), VADER sentiment cache, and LLM readiness:

```bash
./build/cscrape --doctor
```

Create a starter config file (`~/.config/cscrape/config`) so you do not have to repeat `--llm`, `--preset`, or `--concurrency`:

```bash
./build/cscrape --init-config
```

Prefer an interactive walkthrough? Launch `cscrape` with no arguments in any terminal (or pass `-i` / `--interactive`):

```bash
./build/cscrape
```

It asks 3–4 short prompts (mode, input path/query, preset, export path) and prints the reusable one-line CLI command before executing.

---

## 3. Common Workflows (By Use Case)

### A. Quick Web Research & Terminal Report

Positional words trigger a multi-source web search, VADER sentiment scoring, Metal/CPU deduplication, and Markdown table output:

```bash
./build/cscrape "apple mlx metal inference" --rank-gpu
```

Emit clean Markdown or JSONL instead of colored ANSI terminal output:

```bash
./build/cscrape "india nbfc capital adequacy" --md --md-out /tmp/research.md
./build/cscrape "india nbfc capital adequacy" --jsonl -o /tmp/research.jsonl
```

---

### B. Analyze a Direct URL or Local Filing (`PDF`, `HTML`, `TXT`, `MD`)

`cscrape` auto-detects `http://`/`https://` links as `--url` and existing local files/folders as `--filing` (automatically enabling `--extract` verbatim citation verification):

```bash
# Local directory of mixed PDF, HTML, and TXT filings
./build/cscrape data/sample/q2_2026

# Focus extraction using a built-in domain filter preset and custom regex
./build/cscrape data/sample/q2_2026 --preset regulatory --filter "solvency|mortality"

# Fetch and parse a remote PDF directly
./build/cscrape https://example.com/circular.pdf --export /tmp/circular_report
```

---

### C. Compare Two Periods in One Command (`--vs`)

Compare a current folder/file directly against either a **prior folder** or a saved **`.json` snapshot**:

```bash
# Compare Q2 filings directly against Q1 filings and export everything
./build/cscrape data/sample/q2_2026 \
  --vs data/sample/q1_2026 \
  --preset regulatory \
  --export /tmp/q2_comparison
```

This creates `/tmp/q2_comparison.csv`, `/tmp/q2_comparison_alerts.csv`, `/tmp/q2_comparison.xlsx`, `/tmp/q2_comparison.md`, `/tmp/q2_comparison.jsonl`, and `/tmp/q2_comparison.snapshot.json` in a single pass.

You can also compare against the included real-world SEC / Federal Register baseline:

```bash
./build/cscrape data/real/2026_current \
  --vs data/real/baseline_2025.json \
  --export /tmp/real_2026
```

---

## 4. Subcommands Deep Dive

### 4.1 `chain` — Temporal Version & Anomaly Tracking

Track multiple versions of a document/URL over time in SQLite (`.cscrape/chain.db`), archive raw SHA-256 copies in `.cscrape/corpus/<hash>.<ext>`, classify numeric clause trajectories (`stable`, `monotonically_increasing`, `monotonically_decreasing`, `oscillating`), and flag `>2σ` or direction-reversal anomalies.

```bash
cscrape chain track <url_or_dir> [options]
```

**Options:**
- `--interval <name>`: Tracking interval label (default: `weekly`)
- `-n, --versions <N>`: Maximum latest versions to ingest from a directory
- `--db-dir <path>`: State directory holding `chain.db` and `corpus/` (default: `.cscrape`)
- `-o, --output <file.jsonl>`: Write transition records as JSONL
- `--md-out <file.md>`: Write Markdown trajectory & anomaly report
- `--llm <model>` / `--llm-url <url>`: Optional LLM narrative over deterministic trends

**Example:**

```bash
./build/cscrape chain track ./circular_versions/ \
  --interval weekly --versions 5 \
  --output /tmp/transitions.jsonl \
  --md-out /tmp/trajectory.md
```

Re-running on unchanged files is idempotent (SHA-256 deduplicated).

---

### 4.2 `impact` — Cross-Document Dependency & Conflict Analysis

Extract circular/section citations (`RBI/...`, `SEBI/...`, `Section 3.2(b)`), defined terms, obligation phrases (`shall not exceed`, `within N days`, `not later than`), and Indian regulatory bodies (`SEBI`, `RBI`, `IFSCA`, `NPCI`) from a newly ingested document, then index and query a corpus via SQLite FTS5 (`.cscrape/corpus.db`).

```bash
cscrape impact <new_doc> --corpus <dir> [options]
```

**Options:**
- `--corpus <dir>`: Directory of existing corpus documents (`.pdf`, `.html`, `.txt`, `.md`)
- `-o, --output <dir>`: Output directory for `impact_graph.json` and `impact_report.md` (default: `.`)
- `--db-dir <path>`: SQLite state directory holding `corpus.db` (default: `.cscrape`)
- `--llm <model>` / `--llm-url <url>`: Optional executive summary over detected graph edges

**Example:**

```bash
./build/cscrape impact ./new_amendment.pdf \
  --corpus ./circulars/ \
  --output /tmp/impact_out
```

Edges produced in `impact_graph.json`:
- `CITES_SAME_REF`: Shares circular or section identifier
- `SHARES_DEFINED_TERM`: Shares defined regulatory term via FTS5 `MATCH`
- `CONTRADICTS_THRESHOLD`: Conflicting numeric obligation on the same subject

---

### 4.3 `prefilter` — Deterministic Section Relevance Filter

Split large PDFs/filings by Indian & general section numbering (`1.1`, `3.2(b)`, `Annexure A`, `Part II`, `Chapter IV`, `# Heading`), score each section in pure C++ (SQLite FTS5 + TF-IDF cosine + sector triggers + numeric thresholds), and return top-`K` sections as JSONL with **zero LLM calls**.

```bash
cscrape prefilter <doc> [options]
```

**Options:**
- `--sectors "<s1,s2>"`: Built-in sector profiles (`NBFC`, `Payments`, `Banking`, `Insurance`, `SEBI`)
- `--profile <file.json>`: Custom JSON keyword/trigger profile:
  ```json
  {
    "sectors": { "NBFC": ["crar", "net owned fund", "tier 1"] },
    "keywords": ["liquidity coverage ratio", "days"],
    "boost_phrases": ["shall not exceed"]
  }
  ```
- `-k, --top-k <N>`: Number of top-ranked sections to emit (default: `5`)
- `-o, --output <file.jsonl>`: Write JSONL output to file (default: stdout)

**Example:**

```bash
./build/cscrape prefilter data/sample/q2_2026/irdai_solvency_circular.pdf \
  --sectors "Insurance" --top-k 3 --output /tmp/filtered.jsonl
```

---

### 4.4 `verify` — Citation Chain-of-Custody & Stale Audit

Attach or re-verify provenance (`page`, `paragraph`, `char_offset`, `sha256` `version_hash`, `verified_at`, `confidence`, `status`) for every citation in a JSONL report against current source documents on disk.

```bash
cscrape verify --provenance <report.jsonl> [--corpus <dir>] [--output provenance_audit.jsonl] [--model <name>]
```

**Status values:**
- `VERIFIED`: Source SHA-256 hash matches `version_hash` and quote is verified
- `STALE`: Source file's SHA-256 hash has changed since the report was generated
- `UNVERIFIED`: Source matches hash, but quote text was not located
- `MISSING_SOURCE`: Referenced document could not be found

**Example:**

```bash
./build/cscrape verify --provenance /tmp/reports/batch_detail.jsonl \
  --corpus ./circulars/ --output /tmp/provenance_audit.jsonl
```

---

### 4.5 `batch` — End-to-End Multi-Document Pipeline

Orchestrates all stages across a folder of filings in one command: parallel CPU extraction + `prefilter`, serialized `chain` + `impact` SQLite updates + single-context LLM/deterministic extraction + `verify --provenance`, and multi-format export with corrupt-PDF error isolation.

```bash
cscrape batch --source <dir> [options]
```

**Options:**
- `-s, --source <dir>`: Input directory of documents (`.pdf`, `.html`, `.txt`, `.md`)
- `--corpus <dir>`: Optional existing regulatory corpus for cross-document impact checks
- `--sectors "<s1,s2>"` / `--profile <file.json>` / `-k, --top-k <N>`: Prefilter configuration
- `--model <model>` / `--llm-url <url>`: Optional local LLM model & endpoint
- `-o, --output <dir>`: Output directory (default: `./reports`)
- `--db-dir <path>`: SQLite state directory (default: `.cscrape`)
- `-j, --workers <N>`: CPU worker thread count for parallel extraction/prefilter
- `--quiet`: Suppress progress bar on `stderr`

**Outputs written to `<output>/`:**
- `batch_summary.xlsx` (3-sheet workbook: `Findings`, `Change Alerts`, `Sources & Stats`)
- `batch_detail.jsonl` (per-doc timings, findings, and full `provenance` chain-of-custody)
- `batch_report.md` (executive Markdown summary and error breakdown)
- `errors.jsonl` (isolated parse/stage failures)

**Exit codes:** `0` if every file succeeded, `1` if one or more documents failed.

**Example:**

```bash
./build/cscrape batch \
  --source data/sample/q2_2026 \
  --corpus data/sample/q1_2026 \
  --sectors "Insurance" \
  --output /tmp/batch_reports
```

---

### 4.6 `bench-kv` — KV Buffer Pool Benchmark

Profiles single-document baseline vs. `N`-document sequential pooled KV memory reuse and shared system-prompt prefix hit tracking:

```bash
./build/cscrape bench-kv --docs 30
```

---

## 5. Connecting a Local LLM (`mlx-lm`, `llama-server`, `ollama`)

`cscrape` works **100% offline with deterministic C++ extraction** even when no LLM is specified. To enable LLM narrative synthesis or structured extraction:

### Option A: Apple Silicon `mlx_lm.server` (Fastest for repeated runs / batches)

```bash
# Terminal 1: Keep model warm in memory on port 8080
mlx_lm.server --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 8080

# Terminal 2: Run cscrape against local server
./build/cscrape data/real/2026_current --vs data/real/baseline_2025.json \
  --llm mlx-community/Qwen2.5-3B-Instruct-4bit
```

### Option B: Direct single-shot `mlx_lm.generate` (No background server)

```bash
./build/cscrape data/sample/q2_2026 \
  --llm-provider mlx-cli --llm mlx-community/Qwen2.5-3B-Instruct-4bit
```

### Option C: Local `llama-server` (GGUF) or `ollama` (OpenAI-compatible)

```bash
# llama.cpp server (uses persistent keep-alive + cache_prompt prefix reuse in batch mode)
llama-server -m path/to/model.gguf --port 8080
./build/cscrape batch --source ./inbox/ --model local-gguf --llm-url http://127.0.0.1:8080/v1/chat/completions

# Ollama
./build/cscrape "renewable energy" --llm-provider ollama --llm llama3.2 --llm-url http://127.0.0.1:11434/api/chat
```

---

## 6. Configuration File & Environment Variables

### Config File (`~/.config/cscrape/config` or `./.cscraperc`)

Priority order (lowest to highest):
1. `~/.config/cscrape/config` (or `$XDG_CONFIG_HOME/cscrape/config`)
2. `./.cscraperc` (project-local overrides)
3. Environment variables
4. Command-line flags (`--no-config` skips config files completely)

Supported keys (`key = value`, `#` for comments):

```ini
llm_model = mlx-community/Qwen2.5-3B-Instruct-4bit
llm_provider = auto
llm_url = http://127.0.0.1:8080/v1/chat/completions
llm_max_tokens = 650
preset = regulatory
limit = 10
concurrency = 6
timeout = 15
max_chunks = 24
chunk_chars = 1800
dedup_threshold = 0.85
rank_gpu = false
no_color = false
```

### Environment Variables

| Variable | Purpose |
| --- | --- |
| `CSCRAPE_LLM_MODEL` | Default LLM model identifier |
| `CSCRAPE_LLM_PROVIDER` | `auto`, `mlx-server`, `mlx-cli`, `ollama`, or `openai` |
| `CSCRAPE_LLM_URL` | Override default chat completions URL |
| `CSCRAPE_LLM_API_KEY` / `OPENAI_API_KEY` | Bearer token if endpoint requires auth |
| `CSCRAPE_MLX_CLI` / `CSCRAPE_MLX_PYTHON` | Custom `mlx_lm.generate` or venv Python path |
| `NO_COLOR` | Disable ANSI colors in terminal UI |
| `XDG_CONFIG_HOME` / `XDG_CACHE_HOME` | Override config and VADER lexicon cache directories |

---

## 7. Export Formats & Outputs

| Flag | Output | Contents |
| --- | --- | --- |
| `--export <prefix\|dir>` | Bundle of all 6 files | Writes `.csv`, `_alerts.csv`, `.xlsx`, `.md`, `.jsonl`, and `.snapshot.json` |
| `--csv <file.csv>` | Findings table | Effective Date, Issuer, Domain, Topic, Impact, Status, Quote Verified, Verbatim Quote, Source Title/Date/URL |
| `--alerts-csv <file.csv>` | Change alerts table | Severity (`HIGH`/`MEDIUM`/`LOW`), Category, Summary, Previous vs. Current Value, Quote Verified, Source |
| `--xlsx <file.xlsx>` | Multi-sheet Excel | 3 OpenXML sheets (`Findings`, `Change Alerts`, `Sources & Stats`) with auto-filter & styling |
| `--md` / `--md-out <file>` | Markdown report | Executive summary tables, verified citations, change alerts, and takeaways |
| `--jsonl` / `-o <file>` | JSONL stream | ML-ready per-document records + corpus summary + `intel_report` JSON |
| `--save-snapshot <file>` | Snapshot JSON | Reusable content hashes, extracted metrics, and key clauses for future `--vs` diffs |

---

## 8. Troubleshooting

- **Missing VADER lexicon offline**: On first online run `cscrape` caches `vader_lexicon.txt` at `~/.cache/cscrape/vader_lexicon.txt`. Completely offline runs simply leave sentiment fields neutral/null without failing extraction or diffs.
- **Metal GPU unavailable inside sandbox/VM**: Run `./build/cscrape --doctor`. If a sandbox restricts Metal device creation, `cscrape` automatically falls back to CPU cosine/KV pooling.
- **Zero words extracted from scanned PDF**: In-process extraction decodes text and `FlateDecode` streams directly; purely image-only scanned PDFs without embedded text require OCR first.
- **Unknown option vs. file path**: Positional file paths must exist on disk to auto-enable `--filing`; check spelling with `ls` or pass `--filing <path>` explicitly.
