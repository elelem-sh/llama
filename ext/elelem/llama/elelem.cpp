#include "llama.h"
#include "chat.h"
#include "common.h"
#include "fit.h"
#include "log.h"
#include "sampling.h"
#include "ggml-backend.h"
#include "unicode.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

extern "C" {
  struct el_handle {
    common_init_result_ptr init;
    common_chat_templates_ptr tmpls;
    int n_ctx = 0;
    float temp = 0.0f;
    uint32_t seed = 0;
    bool dead = false;
    bool in_generate = false;
    std::vector<llama_token> cached;
    std::string settings;
  };

  // Called with reasoning text as it streams, and with an empty piece as a
  // heartbeat while there is none. A nonzero return cancels the generation.
  typedef int (*el_token_cb)(void *userdata, const char *piece);

  static bool g_backend = false;

  static void el_log_callback(enum ggml_log_level level, const char *text, void * /*user_data*/) {
    if (level < GGML_LOG_LEVEL_WARN) return;
    fputs(text, stderr);
  }

  static void el_default_env(const char *name, const char *value) {
    if (std::getenv(name)) return;
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
  }

  static bool el_ensure_backend(const char *modules = nullptr) {
    if (g_backend) return true;
    el_default_env("GGML_OP_OFFLOAD_MIN_BATCH", "128");
    llama_log_set(el_log_callback, nullptr);
    common_log_set_verbosity_thold(LOG_LEVEL_WARN);
    if (modules && ggml_backend_reg_count() == 0) ggml_backend_load_all_from_path(modules);
    if (ggml_backend_reg_count() == 0) return false;
    llama_backend_init();
    g_backend = true;
    return true;
  }

  const char *el_start(const char *modules) {
    static std::string error;
    if (el_ensure_backend(modules)) return nullptr;
    error = std::string("no CPU backend loaded from ") + (modules ? modules : "the shim");
    return error.c_str();
  }

  const char *el_backend() {
    if (!el_ensure_backend()) return "none";
    for (auto type : {GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU, GGML_BACKEND_DEVICE_TYPE_CPU}) {
      ggml_backend_dev_t dev = ggml_backend_dev_by_type(type);
      if (dev) return ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    }
    return "CPU";
  }

  static const uint32_t EL_DEFAULT_CTX = 32768;
  static const int EL_PREFILL_CHUNK = 128;

  static std::mutex el_fitting;

  static common_params el_params(const char *path, int n_gpu_layers, int n_ctx, int n_threads) {
    common_params params;
    params.model.path = path;
    params.n_ctx = n_ctx > 0 ? n_ctx : std::min(EL_DEFAULT_CTX, common_get_gguf_info(path).n_ctx_train);
    params.n_gpu_layers = n_gpu_layers < 0 && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) ? 0 : n_gpu_layers;
    if (n_gpu_layers == 0) params.devices = {nullptr};
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = n_threads > 0 ? n_threads : common_cpu_get_num_math();
    params.cache_type_k = params.cache_type_v = GGML_TYPE_Q8_0;
    params.swa_full = true;
    params.warmup = false;
    params.fit_params = params.n_gpu_layers < 0;
    params.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    return params;
  }

  static std::string el_describe_settings(const common_params &params, llama_context *ctx) {
    json devices = json::array();
    int64_t host = 0;
    for (const auto &row : common_memory_breakdown_rows(ctx)) {
      int64_t bytes = (int64_t) (row.model + row.context + row.compute);
      if (row.kind == common_memory_breakdown_row::DEVICE) {
        devices.push_back({{"name", row.name}, {"description", row.description}, {"bytes", bytes}, {"weights", row.model}});
      } else {
        host += bytes;
      }
    }

    auto overflowing = std::count_if(params.tensor_buft_overrides.begin(), params.tensor_buft_overrides.end(),
        [](const auto &o) { return o.pattern; });

    json settings = {
      {"n_ctx", llama_n_ctx_seq(ctx)},
      {"n_ctx_train", llama_model_n_ctx_train(llama_get_model(ctx))},
      {"kv_cache", ggml_type_name(params.cache_type_k)},
      {"threads", llama_n_threads(ctx)},
      {"overflowing_layers", overflowing},
      {"devices", devices},
      {"host_bytes", host}
    };
    return settings.dump();
  }

  void *el_open(const char *path, int n_gpu_layers, int n_ctx, int n_threads, float temp, int seed) {
    std::lock_guard<std::mutex> lock(el_fitting);

    if (!el_ensure_backend()) return nullptr;

    try {
      common_params params = el_params(path, n_gpu_layers, n_ctx, n_threads);
      auto handle = std::make_unique<el_handle>();
      handle->init = common_init_from_params(params);
      llama_context *ctx = handle->init->context();
      if (!ctx) return nullptr;

      handle->tmpls = common_chat_templates_init(handle->init->model(), "");
      handle->n_ctx = (int) llama_n_ctx_seq(ctx);
      handle->temp = temp;
      handle->seed = (uint32_t) seed;
      handle->settings = el_describe_settings(params, ctx);
      return handle.release();
    } catch (const std::exception &) {
      return nullptr;
    }
  }

  const char *el_settings(void *handle) {
    return handle ? ((el_handle *) handle)->settings.c_str() : "{}";
  }

  static std::string as_json_string(const json &v) {
    return v.is_string() ? v.get<std::string>() : v.dump();
  }

  // Returned `const char*` values from this file point into a thread_local
  // std::string owned by the callee. The pointer stays valid until that
  // thread calls into this shim again, which is fine because the Ruby side
  // copies the string out (Fiddle::Pointer#to_s) before making another call.
  static const char *el_error(std::string &buf, const std::string &message) {
    json result = {
      {"content", ""},
      {"reasoning", ""},
      {"tool_calls", json::array()},
      {"fallback", false},
      {"harmony_tag_fallback", false},
      {"truncated", false},
      {"error", message}
    };
    buf = result.dump();
    return buf.c_str();
  }

  static const char *el_generate_impl(void *handle, const char *messages_json, const char *tools_json, int max_tokens, el_token_cb on_token, void *userdata) {
    auto *h = (el_handle *) handle;
    const llama_vocab *vocab = llama_model_get_vocab(h->init->model());
    static thread_local std::string buf;

    common_chat_templates_inputs inputs;
    inputs.add_generation_prompt = true;
    inputs.use_jinja = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    inputs.enable_thinking = false;
    common_chat_session session;
    try {
      inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages_json));
      if (tools_json && *tools_json) inputs.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools_json));
      session = common_chat_session(h->tmpls.get(), vocab, inputs);
    } catch (const std::exception &e) {
      return el_error(buf, std::string("invalid request or chat template: ") + e.what());
    }

    json result;

    llama_context *ctx = h->init->context();
    llama_memory_t mem = llama_get_memory(ctx);

    struct cache_guard {
      llama_memory_t mem;
      std::vector<llama_token> *cached;
      bool committed = false;
      ~cache_guard() {
        if (committed) return;
        llama_memory_clear(mem, true);
        cached->clear();
      }
    } guard{mem, &h->cached};

    common_params_sampling sampling;
    sampling.top_k = 20;
    sampling.top_p = 0.8f;
    sampling.min_p = 0.0f;
    sampling.temp = std::max(h->temp, 0.0f);
    sampling.seed = h->seed;
    session.apply_sampling(sampling);
    common_sampler_ptr smpl;
    try {
      smpl.reset(common_sampler_init(h->init->model(), sampling));
    } catch (const std::exception &e) {
      return el_error(buf, std::string("invalid sampling parameters: ") + e.what());
    }

    const std::string prompt = session.prompt().str();
    int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) return el_error(buf, "empty prompt after applying chat template");
    if (n_prompt >= h->n_ctx) {
      return el_error(buf, "prompt of " + std::to_string(n_prompt) + " tokens exceeds context window of " + std::to_string(h->n_ctx));
    }

    std::vector<llama_token> tokens(n_prompt);
    llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), tokens.data(), (int32_t) tokens.size(), true, true);

    auto t0 = std::chrono::steady_clock::now();

    int n_match = 0;
    while (n_match < (int) h->cached.size() && n_match < n_prompt && h->cached[n_match] == tokens[n_match]) {
      n_match++;
    }
    if (n_match == n_prompt) n_match = n_prompt - 1;

    if (n_match > 0 && !llama_memory_seq_rm(mem, 0, n_match, -1)) {
      n_match = 0;
    }
    if (n_match == 0) {
      llama_memory_clear(mem, true);
    }
    h->cached.resize(n_match);
    auto t1 = std::chrono::steady_clock::now();

    auto cancelled = [&]() {
      buf = json{{"cancelled", true}}.dump();
      return buf.c_str();
    };

    auto decode = [&](const llama_token *batch, int n) {
      return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, common_batch_get_one(ctx, batch, n).get());
    };

    // Small chunks so the heartbeat between them lets Ctrl-C land within a
    // fraction of a second on a CPU; llama_process can't be interrupted.
    const int n_batch = std::min((int) llama_n_ubatch(ctx), EL_PREFILL_CHUNK);
    for (int i = n_match; i < n_prompt; i += n_batch) {
      if (on_token && on_token(userdata, "")) return cancelled();
      int n = std::min(n_batch, n_prompt - i);
      if (decode(tokens.data() + i, n) != 0) {
        return el_error(buf, "failed to evaluate prompt (llama_decode failed at token " + std::to_string(i) + " of " + std::to_string(n_prompt) + ")");
      }
      h->cached.insert(h->cached.end(), tokens.begin() + i, tokens.begin() + i + n);
    }
    auto t2 = std::chrono::steady_clock::now();

    // max_tokens<=0 means "no explicit limit": use the full remaining context.
    // Generation still stops early on EOG, so this only matters for models/
    // prompts that would otherwise ramble to the edge of the context window.
    int headroom = h->n_ctx - n_prompt;
    int budget = max_tokens > 0 ? std::min(max_tokens, headroom) : std::max(1, headroom);

    std::string output;
    common_chat_input pending;
    auto parse = [&](bool partial) {
      auto chunk = std::exchange(pending, {});
      return partial ? session.feed(chunk) : session.finish(chunk);
    };
    std::string sent;
    auto stream_reasoning = [&](const std::string &reasoning) {
      std::string chunk;
      if (reasoning.size() > sent.size() && reasoning.compare(0, sent.size(), sent) == 0) {
        chunk = reasoning.substr(sent.size());
        if (!common_utf8_is_complete(chunk)) chunk.clear();
      }
      sent += chunk;
      return on_token(userdata, chunk.c_str()) != 0;
    };
    int n_decoded = 0;
    bool eog = false;
    bool decode_failed = false;
    auto last_flush = std::chrono::steady_clock::now();
    for (int t = 0; t < budget; t++) {
      llama_token id = common_sampler_sample(smpl.get(), ctx, -1);
      common_sampler_accept(smpl.get(), id, true);
      if (llama_vocab_is_eog(vocab, id)) { eog = true; break; }
      std::string piece = common_token_to_piece(vocab, id);
      output += piece;
      pending.append(piece, id);
      n_decoded++;
      if (on_token) {
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double, std::milli>(now - last_flush).count() >= 50.0) {
          std::string reasoning;
          try {
            reasoning = parse(true).reasoning_content;
          } catch (const std::exception &) {
          }
          last_flush = now;
          if (stream_reasoning(reasoning)) return cancelled();
        }
      }
      if (t + 1 < budget && decode(&id, 1) != 0) {
        decode_failed = true;
        break;
      }
      if (t + 1 < budget) h->cached.push_back(id);
    }
    auto t3 = std::chrono::steady_clock::now();

    if (!decode_failed) guard.committed = true;

    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    result["ms_reset"] = ms(t0, t1);
    result["ms_prefill"] = ms(t1, t2);
    result["ms_decode"] = ms(t2, t3);
    result["n_prompt"] = n_prompt;
    result["n_reused"] = n_match;
    result["n_decoded"] = n_decoded;
    result["truncated"] = !eog;
    result["budget"] = budget;

    if (decode_failed) result["error"] = "llama_decode failed during generation";

    common_chat_msg parsed;
    try {
      parsed = parse(false);
    } catch (const std::exception &) {
      parsed.content = output;
    }
    if (on_token && !sent.empty()) stream_reasoning(parsed.reasoning_content);

    auto known_tool = [&inputs](const std::string &name) {
      if (name.empty()) return false;
      for (const auto &tool : inputs.tools) {
        if (tool.name == name) return true;
      }
      return false;
    };

    bool fallback_used = false;
    if (parsed.tool_calls.empty() && !inputs.tools.empty()) {
      size_t a = output.find('{'), b = output.rfind('}');
      if (a != std::string::npos && b != std::string::npos && b > a) {
        try {
          json j = json::parse(output.substr(a, b - a + 1));
          std::string name = j.value("name", "");
          if (known_tool(name) && j.contains("arguments")) {
            common_chat_tool_call tc;
            tc.name = name;
            tc.arguments = as_json_string(j["arguments"]);
            parsed.tool_calls.push_back(tc);
            parsed.content.clear();
            fallback_used = true;
          }
        } catch (...) { /* not a tool call; leave content as-is */ }
      }
    }

    bool harmony_tag_fallback_used = false;
    if (parsed.tool_calls.empty() && !inputs.tools.empty()) {
      static const std::string tag = "to=functions.";
      static const std::string msg_tag = "<|message|>";
      size_t search_from = output.size();
      for (;;) {
        size_t t = output.rfind(tag, search_from);
        if (t == std::string::npos) break;
        size_t name_start = t + tag.length();
        size_t name_end = name_start;
        while (name_end < output.size() && (isalnum((unsigned char) output[name_end]) || output[name_end] == '_')) name_end++;
        std::string name = output.substr(name_start, name_end - name_start);

        size_t m = output.find(msg_tag, name_end);
        if (known_tool(name) && m != std::string::npos) {
          size_t arg_start = m + msg_tag.length();
          size_t a = output.find('{', arg_start), b = output.rfind('}');

          if (a != std::string::npos && b != std::string::npos && b > a) {
            try {
              json args = json::parse(output.substr(a, b - a + 1));
              common_chat_tool_call tc;
              tc.name = name;
              tc.arguments = as_json_string(args);
              parsed.tool_calls.push_back(tc);
              parsed.content.clear();
              harmony_tag_fallback_used = true;
            } catch (...) { /* bare JSON didn't parse; give up on this tag */ }
          }
        }
        if (harmony_tag_fallback_used || t == 0) break;
        search_from = t - 1;
      }
    }

    result["fallback"] = fallback_used;
    result["harmony_tag_fallback"] = harmony_tag_fallback_used;
    result["content"] = parsed.content;
    result["reasoning"] = parsed.reasoning_content;
    result["tool_calls"] = json::array();
    int i = 0;
    for (const auto &tc : parsed.tool_calls) {
      result["tool_calls"].push_back({
          {"id", tc.id.empty() ? "call_" + std::to_string(i) : tc.id},
          {"name", tc.name},
          {"arguments", tc.arguments}
          });
      i++;
    }

    buf = result.dump();
    return buf.c_str();
  }

  const char *el_generate(void *handle, const char *messages_json, const char *tools_json, int max_tokens, el_token_cb on_token, void *userdata) {
    static thread_local std::string errbuf;
    if (!handle) return el_error(errbuf, "null handle");
    if (!messages_json) return el_error(errbuf, "null messages");
    auto *h = (el_handle *) handle;
    if (h->dead) return el_error(errbuf, "handle is unusable after a previous fatal error");
    if (h->in_generate) return el_error(errbuf, "generate is not reentrant");

    h->in_generate = true;
    struct reentrancy_guard {
      el_handle *h;
      ~reentrancy_guard() { h->in_generate = false; }
    } guard{h};

    try {
      return el_generate_impl(handle, messages_json, tools_json, max_tokens, on_token, userdata);
    } catch (const std::exception &e) {
      ((el_handle *) handle)->dead = true;
      return el_error(errbuf, e.what());
    } catch (...) {
      ((el_handle *) handle)->dead = true;
      return el_error(errbuf, "unknown exception in el_generate");
    }
  }

  void el_close(void *handle) {
    auto *h = (el_handle *) handle;
    if (!h) return;
    if (h->dead) (void) h->init.release();
    delete h;
  }
}  // extern "C"
