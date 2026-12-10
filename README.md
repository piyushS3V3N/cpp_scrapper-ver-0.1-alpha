# Web Scraper with Sentiment Analysis (`cscrape`)
[![CMake](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml/badge.svg)](https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/actions/workflows/cmake.yml)

A modern C++20 web scraper and sentiment analysis pipeline that queries DuckDuckGo, fetches result pages concurrently with `libcurl`, extracts clean text and metadata with `libxml2`, scores sentiment with a cached VADER lexicon, and optionally exports ML-ready JSONL records.

## Features

- **Concurrent fetching**: Bounded worker pool over RAII-managed `libcurl` handles with connect/total timeouts, redirect limits, size caps, and automatic decompression.
- **Resilient multi-source search & clean HTML extraction**: Queries DuckDuckGo HTML with automatic fallbacks to DuckDuckGo Lite and Bing RSS when rate-limited, strips boilerplate (`header`, `nav`, `footer`, `aside`, `sup.reference`, `.navbox`, `script`, `style`), isolates `<main>`/`<article>` content, and extracts metadata, headings, and `application/ld+json`.
- **Contextual pattern synthesis & Markdown terminal UI**: Extracts domain categories, clean entities, contextualized quantitative metrics, and key takeaways, then renders structured Markdown (Unicode box tables, headings, inline highlights, citations, and LLM synthesis) directly in the terminal UI or exports raw `.md` reports (`--md`, `--md-out`).
- **Apple Silicon `mlx-lm` backend (`--llm`)**: Defaults to Apple's native **`mlx-lm`** stack on Metal GPU — connecting to `mlx_lm.server` (`http://127.0.0.1:8080/v1/chat/completions`) with automatic fallback to `mlx_lm.generate` (`mlx-cli`), plus optional `ollama` / `openai` compatibility.
- **Native Apple Metal GPU (`mlx` C++)**: Uses Homebrew `mlx` (`libmlx.dylib`) directly in C++20 for GPU L2-normalized feature embeddings and cosine similarity (`matmul`).
- **Cached VADER sentiment**: Downloads and caches `vader_lexicon.txt` once (`$XDG_CACHE_HOME/cscrape/` or `~/.cache/cscrape/`), returning `std::optional<SentimentResult>` with compound score, mean score, matched token ratio, and label.
- **Apple Metal GPU similarity & deduplication (`mlx-c`)**: On macOS with `mlx-c` installed, computes L2-normalized feature embeddings and pairwise cosine similarity (`matmul`) on the Metal GPU to score query relevance and flag near-duplicate/syndicated pages (with a portable CPU fallback elsewhere).
- **ML-ready JSONL export**: Emit one JSON object per scraped page (`--jsonl` or `--out dataset.jsonl`) for direct ingestion into HuggingFace `datasets`, MLX, PyTorch, or RAG pipelines.

## Prerequisites

### macOS (Homebrew)

```bash
brew install cmake curl libxml2 pkgconf mlx mlx-lm
```

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y cmake g++ libcurl4-openssl-dev libxml2-dev pkg-config
```

## Building & Testing

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Usage

```bash
./build/cscrape [options] <query>
```

Options:
- `-q, --query <text>`: Search query (or pass as positional argument)
- `-n, --limit <count>`: Maximum search results to fetch (default: `10`)
- `-j, --concurrency <n>`: Concurrent HTTP workers (default: `6`)
- `-t, --timeout <sec>`: Per-request timeout in seconds (default: `15`)
- `--lexicon <path>`: Custom path to VADER lexicon file or cache location
- `--rank-gpu`: Re-rank results by Metal GPU query relevance
- `--dedup-threshold <x>`: Near-duplicate cosine similarity threshold `[0..1]` (default: `0.85`)
- `--gpu-info`: Print Apple Metal / MLX-C GPU device info and exit
- `--llm <model>`: Synthesize cross-source patterns via `mlx-lm` (e.g., `mlx-community/Qwen2.5-3B-Instruct-4bit`)
- `--llm-url <url>`: Override LLM endpoint URL (default: `http://127.0.0.1:8080/v1/chat/completions`)
- `--llm-provider <p>`: Backend mode: `auto`, `mlx-server`, `mlx-cli`, `ollama`, or `openai`
- `--llm-max-tokens <n>`: Max generation tokens (default: `450`)
- `--mlx-cli <bin>`: Path to `mlx_lm.generate` binary (default: `mlx_lm.generate` or `$CSCRAPE_MLX_CLI`)
- `--mlx-python <path>`: Optional Python venv interpreter containing `mlx_lm` (or `$CSCRAPE_MLX_PYTHON`)
- `--llm-api-key <key>`: Optional bearer token (or set `CSCRAPE_LLM_API_KEY` / `OPENAI_API_KEY`)
- `--md`: Emit raw Markdown report to stdout
- `--md-out <file.md>`: Write raw Markdown report to a `.md` file
- `--no-color`: Disable ANSI styling in terminal Markdown UI
- `--jsonl`: Stream JSONL records + corpus summary to stdout
- `-o, --out <file.jsonl>`: Write JSONL records + corpus summary to a file

Examples:

```bash
./build/cscrape --gpu-info
./build/cscrape --limit 8 --rank-gpu --out results.jsonl "apple mlx metal"

# Option A: Warm mlx_lm.server on Apple Metal GPU (recommended for repeated queries)
mlx_lm.server --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 8080
./build/cscrape --limit 8 --rank-gpu --llm mlx-community/Qwen2.5-3B-Instruct-4bit "india renewable energy"

# Option B: Direct single-shot mlx-lm CLI execution (no background server needed)
./build/cscrape --limit 8 --rank-gpu --llm-provider mlx-cli --llm mlx-community/Qwen2.5-3B-Instruct-4bit "india renewable energy"
```
