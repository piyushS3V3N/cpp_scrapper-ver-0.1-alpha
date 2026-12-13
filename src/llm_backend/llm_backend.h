#pragma once

#include "pattern_analysis.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

enum class LlmProvider {
    Auto,
    MlxLmServer,
    MlxLmCli,
    Ollama,
    OpenAI
};

struct LlmConfig {
    std::string model;
    std::string endpoint_url = "http://127.0.0.1:8080/v1/chat/completions";
    std::string api_key;
    std::string mlx_cli_bin = "mlx_lm.generate";
    std::string mlx_python;
    LlmProvider provider = LlmProvider::Auto;
    long timeout_sec = 120;
    std::size_t max_tokens = 650;
    double temperature = 0.2;
};

struct LlmSynthesisResult {
    bool ok = false;
    std::string provider_used;
    std::string model;
    std::string content;
    std::string error;
    double elapsed_ms = 0.0;
};

/// Builds a compact, high-signal prompt from extracted entities, metrics,
/// source categories, and extractive key sentences across the corpus.
std::string build_corpus_synthesis_prompt(
    std::string_view query,
    const std::vector<CorpusDocumentInput>& docs,
    const CorpusPatterns& corpus);

/// Extracts and unescapes the assistant text from mlx_lm.server / OpenAI / Ollama JSON responses.
std::string extract_llm_response_text(std::string_view json_body);

/// Extracts the generated response from `python3 -m mlx_lm generate` stdout.
std::string parse_mlx_cli_output(std::string_view raw_stdout);

/// Sends an explicit system + user prompt to mlx-lm (server or CLI) or a compatible backend.
LlmSynthesisResult generate_llm_completion(
    std::string_view system_msg,
    std::string_view user_prompt,
    const LlmConfig& config);

/// Sends the corpus pattern synthesis request to mlx-lm (server or CLI) or a compatible backend.
LlmSynthesisResult synthesize_corpus_with_llm(
    std::string_view query,
    const std::vector<CorpusDocumentInput>& docs,
    const CorpusPatterns& corpus,
    const LlmConfig& config);
