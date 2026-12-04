// HTTP server for the CPU GPT-2 engine. Loads weights once, then serves
// generation requests on localhost.
//
// Reuses inference/main.cc as-is (its main() is renamed so ours runs).
//
// Build & run from cpu/server (so ../weights resolves):
//   clang++ -std=c++20 -O3 -I../inference -Iinclude -o gpt2-server server.cc
//   ./gpt2-server            # port 8080
//   ./gpt2-server 9000       # custom port
//
// Endpoints:
//   GET  /          -> web UI (ui/index.html)
//   GET  /health    -> "ok"
//   POST /generate  {"prompt": "...", "tokens": 30,
//                    "temperature": 0.8, "top_k": 40, "seed": 123}
//                   -> {"text": "...", "prompt_tokens": N, "generated_tokens": M,
//                       "seconds": S, "tok_per_sec": R}

#define main engine_main
#include "../inference/main.cc"
#undef main

#include "httplib.h"

#include <chrono>
#include <mutex>
#include <optional>

using json = nlohmann::json;

// main.cc's tokenize() calls std::exit on an unknown token, which would kill
// the server. Same steps, but reports failure instead.
std::optional<std::vector<int>> tryTokenize(const std::string &text) {
  std::vector<int> ids;
  for (const std::string &piece : preTokenize(text)) {
    std::string encoded;
    for (unsigned char b : piece)
      encoded += utf8Encode(byteEncoder[b]);
    for (const std::string &tok : bpe(encoded)) {
      auto it = gpt2TokenToTokenId.find(tok);
      if (it == gpt2TokenToTokenId.end())
        return std::nullopt;
      ids.push_back(it->second);
    }
  }
  return ids;
}

void sendError(httplib::Response &res, int status, const std::string &msg) {
  res.status = status;
  res.set_content(json{{"error", msg}}.dump() + "\n", "application/json");
}

int main(int argc, char **argv) {
  const int port = argc > 1 ? std::atoi(argv[1]) : 8080;
  constexpr int END_OF_TEXT = 50256;

  loadVocab();
  gptWeights weights;
  std::mt19937 rng{std::random_device{}()};
  std::mutex modelMutex; // one generation at a time

  httplib::Server server;

  // e.g. {"tokens": "abc"}: json .value()/.get() throw on wrong types
  server.set_exception_handler([](const httplib::Request &,
                                  httplib::Response &res,
                                  std::exception_ptr ep) {
    try {
      std::rethrow_exception(ep);
    } catch (const nlohmann::json::exception &e) {
      sendError(res, 400, std::string("bad field type: ") + e.what());
    } catch (const std::exception &e) {
      sendError(res, 500, e.what());
    }
  });

  server.Get("/health", [](const httplib::Request &, httplib::Response &res) {
    res.set_content("ok\n", "text/plain");
  });

  // Web UI. Read on every request so edits show up without a rebuild.
  server.Get("/", [](const httplib::Request &, httplib::Response &res) {
    std::ifstream f("ui/index.html");
    if (!f)
      return sendError(res, 404, "ui/index.html not found (run from cpu/server)");
    std::string html((std::istreambuf_iterator<char>(f)), {});
    res.set_content(html, "text/html; charset=utf-8");
  });

  server.Post("/generate", [&](const httplib::Request &req,
                               httplib::Response &res) {
    json body;
    try {
      body = json::parse(req.body);
    } catch (const std::exception &) {
      return sendError(res, 400, "body must be JSON");
    }

    if (!body.contains("prompt") || !body["prompt"].is_string() ||
        body["prompt"].get<std::string>().empty())
      return sendError(res, 400, "\"prompt\" must be a non-empty string");
    const auto prompt = body["prompt"].get<std::string>();

    const int tokens = body.value("tokens", 30);
    const float temperature = body.value("temperature", 0.8f);
    const int topK = body.value("top_k", 40);
    if (tokens < 1 || tokens > CONTEXT_LENGTH)
      return sendError(res, 400, "\"tokens\" must be 1.." +
                                     std::to_string(CONTEXT_LENGTH));
    if (temperature <= 0.0f)
      return sendError(res, 400, "\"temperature\" must be > 0");
    if (topK < 1 || topK > VOCAB_SIZE)
      return sendError(res, 400, "\"top_k\" must be 1.." +
                                     std::to_string(VOCAB_SIZE));

    auto ids = tryTokenize(prompt);
    if (!ids)
      return sendError(res, 400,
                       "prompt contains characters the tokenizer can't handle");
    if (static_cast<int>(ids->size()) >= CONTEXT_LENGTH)
      return sendError(res, 400, "prompt is longer than the context window");
    const int promptTokens = static_cast<int>(ids->size());

    std::lock_guard<std::mutex> lock(modelMutex);
    std::mt19937 localRng = body.contains("seed")
                                ? std::mt19937(body["seed"].get<uint32_t>())
                                : std::mt19937(rng());

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> generated;
    while (static_cast<int>(generated.size()) < tokens &&
           static_cast<int>(ids->size()) < CONTEXT_LENGTH) {
      int next = gpt(weights, *ids, topK, temperature, localRng);
      ids->push_back(next);
      generated.push_back(next);
      if (next == END_OF_TEXT)
        break;
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();

    std::cerr << "generated " << generated.size() << " tokens in " << secs
              << "s\n";

    res.set_content(json{{"text", detokenize(generated)},
                         {"prompt_tokens", promptTokens},
                         {"generated_tokens", generated.size()},
                         {"seconds", secs},
                         {"tok_per_sec", generated.size() / secs}}
                            .dump() +
                        "\n",
                    "application/json");
  });

  std::cerr << "listening on http://127.0.0.1:" << port << "\n";
  if (!server.listen("127.0.0.1", port)) {
    std::cerr << "failed to listen on port " << port << " (in use?)\n";
    return 1;
  }
}
