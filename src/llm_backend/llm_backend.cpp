#include "llm_backend.h"
#include "common/json_mini.h"
#include "web_scraping.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::string json_escape_str(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (const char raw_ch : input) {
        const auto ch = static_cast<unsigned char>(raw_ch);
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string extract_llm_error_message(std::string_view json_body) {
    const auto root = json_mini::parse(json_body);
    if (!root.has_value()) return {};

    if (const auto* err = root->get("error")) {
        if (const auto* s = err->as_string()) {
            return *s;
        }
        if (const auto* msg = err->get("message")) {
            if (const auto* s = msg->as_string()) {
                return *s;
            }
        }
    }
    if (const auto* msg = root->get("message")) {
        if (const auto* s = msg->as_string()) {
            return *s;
        }
    }
    return {};
}

std::string trim_sv(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

LlmProvider resolve_http_provider(const LlmConfig& config) {
    if (config.provider != LlmProvider::Auto) {
        return config.provider;
    }
    if (config.endpoint_url.find(":11434") != std::string::npos ||
        config.endpoint_url.find("/api/chat") != std::string::npos) {
        return LlmProvider::Ollama;
    }
    if (!config.api_key.empty() ||
        config.endpoint_url.find("openai.com") != std::string::npos ||
        config.endpoint_url.find("openrouter.ai") != std::string::npos ||
        config.endpoint_url.find("api.groq.com") != std::string::npos ||
        config.endpoint_url.find("api.together.xyz") != std::string::npos ||
        (config.endpoint_url.rfind("https://", 0) == 0 &&
         config.endpoint_url.find("127.0.0.1") == std::string::npos &&
         config.endpoint_url.find("localhost") == std::string::npos)) {
        return LlmProvider::OpenAI;
    }
    return LlmProvider::MlxLmServer;
}

LlmSynthesisResult run_mlx_cli(
    const std::string& system_msg,
    const std::string& prompt,
    const LlmConfig& config) {
    LlmSynthesisResult out;
    out.provider_used = "mlx-lm-cli";
    out.model = config.model;

#if defined(_WIN32)
    out.error = "mlx-lm CLI subprocess mode is only supported on macOS/POSIX";
    return out;
#else
    const auto t_start = std::chrono::steady_clock::now();

    int stdout_pipe[2] = {-1, -1};
    int stderr_pipe[2] = {-1, -1};
    if (pipe(stdout_pipe) != 0 || pipe(stderr_pipe) != 0) {
        if (stdout_pipe[0] != -1) { close(stdout_pipe[0]); close(stdout_pipe[1]); }
        if (stderr_pipe[0] != -1) { close(stderr_pipe[0]); close(stderr_pipe[1]); }
        out.error = "Failed to create pipes for mlx_lm subprocess";
        return out;
    }

    const std::string max_tok_str = std::to_string(config.max_tokens);
    std::ostringstream temp_oss;
    temp_oss << std::fixed << std::setprecision(2) << config.temperature;
    const std::string temp_str = temp_oss.str();

    const bool use_python_module = !config.mlx_python.empty();
    const std::string exec_bin = use_python_module
        ? config.mlx_python
        : (config.mlx_cli_bin.empty() ? "mlx_lm.generate" : config.mlx_cli_bin);

    const pid_t pid = fork();
    if (pid < 0) {
        close(stdout_pipe[0]); close(stdout_pipe[1]);
        close(stderr_pipe[0]); close(stderr_pipe[1]);
        out.error = "Failed to fork mlx_lm subprocess";
        return out;
    }

    if (pid == 0) {
        dup2(stdout_pipe[1], STDOUT_FILENO);
        dup2(stderr_pipe[1], STDERR_FILENO);
        close(stdout_pipe[0]); close(stdout_pipe[1]);
        close(stderr_pipe[0]); close(stderr_pipe[1]);

        std::vector<std::string> args;
        if (use_python_module) {
            args = {config.mlx_python, "-m", "mlx_lm", "generate"};
        } else {
            args = {exec_bin};
        }
        if (!config.model.empty()) {
            args.push_back("--model");
            args.push_back(config.model);
        }
        args.push_back("--system-prompt");
        args.push_back(system_msg);
        args.push_back("--prompt");
        args.push_back(prompt);
        args.push_back("--max-tokens");
        args.push_back(max_tok_str);
        args.push_back("--temp");
        args.push_back(temp_str);
        args.push_back("--verbose");
        args.push_back("False");

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        std::transform(args.begin(), args.end(), std::back_inserter(argv),
                       [](const std::string& a) { return const_cast<char*>(a.c_str()); });
        argv.push_back(nullptr);

        execvp(exec_bin.c_str(), argv.data());
        _exit(127);
    }

    close(stdout_pipe[1]);
    close(stderr_pipe[1]);

    std::string raw_stdout;
    std::string raw_stderr;
    struct pollfd fds[2]{};
    fds[0].fd = stdout_pipe[0];
    fds[0].events = POLLIN;
    fds[1].fd = stderr_pipe[0];
    fds[1].events = POLLIN;

    int open_pipes = 2;
    char chunk[4096];
    while (open_pipes > 0) {
        const int rc = poll(fds, 2, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int idx = 0; idx < 2; ++idx) {
            if (fds[idx].fd < 0) continue;
            if (fds[idx].revents & (POLLIN | POLLHUP | POLLERR)) {
                const ssize_t n = read(fds[idx].fd, chunk, sizeof(chunk));
                if (n > 0) {
                    std::string& target = (idx == 0) ? raw_stdout : raw_stderr;
                    target.append(chunk, static_cast<std::size_t>(n));
                } else if (n == 0 || errno != EINTR) {
                    close(fds[idx].fd);
                    fds[idx].fd = -1;
                    --open_pipes;
                }
            }
        }
    }
    for (int idx = 0; idx < 2; ++idx) {
        if (fds[idx].fd >= 0) close(fds[idx].fd);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    const auto t_end = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (WEXITSTATUS(status) == 127) {
            out.error = "Executable '" + exec_bin + "' not found (install with: brew install mlx-lm)";
        } else if (raw_stderr.find("No module named") != std::string::npos) {
            out.error = "Python module 'mlx_lm' not found under '" + exec_bin +
                        "' (install with: pip install mlx-lm)";
        } else {
            const std::string err_msg = trim_sv(raw_stderr);
            out.error = err_msg.empty()
                ? ("mlx_lm subprocess exited with code " + std::to_string(WEXITSTATUS(status)))
                : err_msg;
        }
        return out;
    }

    out.content = parse_mlx_cli_output(raw_stdout);
    if (out.content.empty()) {
        out.error = "mlx_lm produced empty output";
        return out;
    }

    out.ok = true;
    return out;
#endif
}

} // namespace

std::string build_corpus_synthesis_prompt(
    std::string_view query,
    const std::vector<CorpusDocumentInput>& docs,
    const CorpusPatterns& corpus) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);

    const auto now = std::chrono::system_clock::now();
    const std::time_t now_t = std::chrono::system_clock::to_time_t(now);
    std::tm utc_tm{};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &now_t);
#else
    gmtime_r(&now_t, &utc_tm);
#endif
    char date_buf[16]{};
    std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%d", &utc_tm);

    oss << "Query: \"" << query << "\" | Reference date (UTC): " << date_buf;
    if (corpus.has_sentiment) {
        oss << " | Overall stance: " << corpus.consensus_stance
            << " (avg=" << corpus.avg_sentiment << ")";
    }
    oss << "\n\nSOURCE EVIDENCE:\n";
    std::size_t included = 0;
    for (std::size_t i = 0; i < docs.size() && included < 7; ++i) {
        const auto& d = docs[i];
        if (!d.fetch_ok || d.document.word_count == 0) continue;
        if (d.is_near_duplicate) continue;
        if (d.document.description.empty() && d.patterns.key_sentences.empty()) {
            continue;
        }
        ++included;

        oss << "[" << (i + 1) << "] " << (d.document.title.empty() ? d.url : d.document.title)
            << " (" << d.patterns.source_category << ", " << d.patterns.domain;
        if (d.sentiment_compound.has_value()) {
            oss << ", sent=" << *d.sentiment_compound;
        }
        oss << ")\n";
        if (!d.document.description.empty()) {
            oss << "  Summary: " << d.document.description << "\n";
        }
        for (const auto& sent : d.patterns.key_sentences) {
            oss << "  - " << sent << "\n";
        }
    }

    oss << "\nSTRICT GROUNDING RULES:\n"
        << "- End EVERY bullet with source citation(s) like [1] or [2][3]. Never repeat a fact across bullets.\n"
        << "- Never write meta-commentary ('the corpus mentions', 'sources provide an overview'). State facts directly.\n"
        << "- Never expand acronyms unless defined verbatim in SOURCE EVIDENCE.\n"
        << "- Treat dates relative to " << date_buf << ".\n\n"
        << "TASK:\n"
        << "Write concise, high-signal Markdown directly answering what matters for \"" << query << "\":\n"
        << "### Key Insights\n"
        << "- Core development, policy, or fact with concrete numbers [1]\n"
        << "(3-4 sharp one-line bullets)\n"
        << "### Perspectives & Framing\n"
        << "- Contrast how the cited sources differ in focus or sentiment [1][2]\n"
        << "(1-2 sharp bullets comparing the fetched sources above)\n";

    return oss.str();
}

std::string extract_llm_response_text(std::string_view json_body) {
    const auto root = json_mini::parse(json_body);
    if (!root.has_value()) return {};

    // OpenAI / mlx_lm.server: choices[0].message.content (or choices[0].text)
    if (const auto* choices = root->get("choices")) {
        if (const auto* first = choices->at(0)) {
            if (const auto* msg = first->get("message")) {
                if (const auto* content = msg->get("content")) {
                    if (const auto* s = content->as_string(); s && !s->empty()) {
                        return *s;
                    }
                }
            }
            if (const auto* text = first->get("text")) {
                if (const auto* s = text->as_string(); s && !s->empty()) {
                    return *s;
                }
            }
        }
    }

    // Ollama /api/chat: message.content
    if (const auto* msg = root->get("message")) {
        if (const auto* content = msg->get("content")) {
            if (const auto* s = content->as_string(); s && !s->empty()) {
                return *s;
            }
        }
    }

    // Ollama /api/generate: response
    if (const auto* resp = root->get("response")) {
        if (const auto* s = resp->as_string(); s && !s->empty()) {
            return *s;
        }
    }

    return {};
}

std::string parse_mlx_cli_output(std::string_view raw_stdout) {
    static constexpr std::string_view kSep = "==========";
    const std::size_t first = raw_stdout.find(kSep);
    if (first == std::string_view::npos) {
        return trim_sv(raw_stdout);
    }

    const std::size_t after_first = first + kSep.size();
    const std::size_t second = raw_stdout.find(kSep, after_first);
    if (second != std::string_view::npos) {
        return trim_sv(raw_stdout.substr(after_first, second - after_first));
    }

    // Older mlx_lm versions emit a single "==========" divider after the generated text.
    return trim_sv(raw_stdout.substr(0, first));
}

LlmSynthesisResult generate_llm_completion(
    std::string_view system_msg,
    std::string_view user_prompt,
    const LlmConfig& config) {
    LlmSynthesisResult out;
    out.model = config.model;

    if (config.model.empty()) {
        out.error = "No LLM model specified";
        return out;
    }

    const std::string sys_str(system_msg);
    const std::string prompt_str(user_prompt);

    if (config.provider == LlmProvider::MlxLmCli) {
        return run_mlx_cli(sys_str, prompt_str, config);
    }

    const LlmProvider provider = resolve_http_provider(config);
    if (provider == LlmProvider::Ollama) {
        out.provider_used = "ollama";
    } else if (provider == LlmProvider::OpenAI) {
        out.provider_used = "openai-compatible";
    } else {
        out.provider_used = "mlx-lm-server";
    }

    std::ostringstream payload;
    payload << std::fixed << std::setprecision(4);
    if (provider == LlmProvider::Ollama) {
        payload << "{"
                << "\"model\":\"" << json_escape_str(config.model) << "\","
                << "\"stream\":false,"
                << "\"options\":{\"temperature\":" << config.temperature
                << ",\"num_predict\":" << config.max_tokens << "},"
                << "\"messages\":["
                << "{\"role\":\"system\",\"content\":\"" << json_escape_str(sys_str) << "\"},"
                << "{\"role\":\"user\",\"content\":\"" << json_escape_str(prompt_str) << "\"}"
                << "]}";
    } else {
        payload << "{"
                << "\"model\":\"" << json_escape_str(config.model) << "\","
                << "\"temperature\":" << config.temperature << ","
                << "\"max_tokens\":" << config.max_tokens << ","
                << "\"messages\":["
                << "{\"role\":\"system\",\"content\":\"" << json_escape_str(sys_str) << "\"},"
                << "{\"role\":\"user\",\"content\":\"" << json_escape_str(prompt_str) << "\"}"
                << "]}";
    }

    std::vector<std::string> headers;
    if (!config.api_key.empty()) {
        headers.push_back("Authorization: Bearer " + config.api_key);
    }

    const FetchResult resp = post_json(config.endpoint_url, payload.str(), headers, config.timeout_sec);
    out.elapsed_ms = resp.elapsed_ms;

    if (!resp.error.empty()) {
        // In Auto mode when mlx_lm.server isn't running, try mlx_lm CLI automatically.
        if (config.provider == LlmProvider::Auto && provider == LlmProvider::MlxLmServer) {
            auto cli_res = run_mlx_cli(sys_str, prompt_str, config);
            if (cli_res.ok) {
                return cli_res;
            }
            out.error = "mlx_lm.server not reachable at " + config.endpoint_url +
                        " and mlx_lm CLI fallback failed (" + cli_res.error + ")";
            return out;
        }
        out.error = resp.error + " (is the LLM server running at " + config.endpoint_url + "?)";
        return out;
    }

    if (resp.http_status < 200 || resp.http_status >= 300) {
        const std::string api_err = extract_llm_error_message(resp.body);
        out.error = "HTTP " + std::to_string(resp.http_status) +
                    (api_err.empty() ? "" : (": " + api_err));
        return out;
    }

    out.content = extract_llm_response_text(resp.body);
    if (out.content.empty()) {
        out.error = "Unable to parse assistant response from LLM JSON payload";
        return out;
    }

    out.ok = true;
    return out;
}

LlmSynthesisResult synthesize_corpus_with_llm(
    std::string_view query,
    const std::vector<CorpusDocumentInput>& docs,
    const CorpusPatterns& corpus,
    const LlmConfig& config) {
    const std::string prompt = build_corpus_synthesis_prompt(query, docs, corpus);
    const std::string system_msg =
        "You are a factual multi-source intelligence analyst. Ground every claim strictly in the provided corpus, cite [#] source numbers, and never expand acronyms or extrapolate facts not present in the evidence.";
    return generate_llm_completion(system_msg, prompt, config);
}
