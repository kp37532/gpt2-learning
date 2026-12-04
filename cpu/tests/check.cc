// Compares the C++ engine against Hugging Face (reference.json).
// Reuses inference/main.cc as-is: its main() is renamed so ours runs instead.
//
// Build & run from cpu/tests (so ../weights resolves):
//   clang++ -std=c++20 -O3 -I../inference -o check check.cc && ./check

#define main engine_main
#include "../inference/main.cc"
#undef main

int argmax(const tensor &v) {
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

std::string idsToString(const std::vector<int> &ids) {
  std::string s;
  for (int id : ids)
    s += std::to_string(id) + " ";
  return s;
}

int main() {
  constexpr float LOGIT_TOLERANCE = 1e-2f; // float32, different op order

  std::ifstream f("reference.json");
  if (!f) {
    std::cerr << "reference.json missing - run hf_reference.py first\n";
    return 1;
  }
  const auto ref = nlohmann::json::parse(f);

  loadVocab();
  gptWeights weights;

  int failures = 0;
  for (const auto &c : ref.at("cases")) {
    const auto prompt = c.at("prompt").get<std::string>();
    const auto refIds = c.at("ids").get<std::vector<int>>();
    const auto refLogits = c.at("logits").get<std::vector<float>>();
    const auto refGreedy = c.at("greedy").get<std::vector<int>>();

    std::cout << "\n=== " << nlohmann::json(prompt).dump() << "\n";

    // 1. tokenizer
    auto ids = tokenize(prompt);
    const bool tokOk = ids == refIds;
    std::cout << (tokOk ? "  PASS" : "  FAIL") << " tokenizer";
    if (!tokOk) {
      std::cout << "\n    ours: " << idsToString(ids)
                << "\n    hf:   " << idsToString(refIds);
      failures++;
    }
    std::cout << "\n";

    // 2. logits (use HF ids so a tokenizer bug doesn't hide model results)
    auto hidden = forwardModel(weights, refIds);
    auto logits =
        logitsForLastToken(weights, hidden, static_cast<int>(refIds.size()));
    float maxDiff = 0.0f;
    for (size_t i = 0; i < logits.size(); i++)
      maxDiff = std::max(maxDiff, std::abs(logits[i] - refLogits[i]));
    const bool topOk = argmax(logits) == argmax(refLogits);
    const bool logitsOk = maxDiff < LOGIT_TOLERANCE && topOk;
    std::cout << (logitsOk ? "  PASS" : "  FAIL")
              << " logits  max|diff|=" << maxDiff
              << "  top token ours=" << argmax(logits)
              << " hf=" << argmax(refLogits) << "\n";
    if (!logitsOk)
      failures++;

    // 3. greedy generation
    std::vector<int> seq = refIds, greedy;
    for (size_t t = 0; t < refGreedy.size(); t++) {
      auto h = forwardModel(weights, seq);
      int next = argmax(logitsForLastToken(weights, h,
                                           static_cast<int>(seq.size())));
      seq.push_back(next);
      greedy.push_back(next);
    }
    const bool greedyOk = greedy == refGreedy;
    std::cout << (greedyOk ? "  PASS" : "  FAIL") << " greedy  "
              << nlohmann::json(detokenize(greedy)).dump() << "\n";
    if (!greedyOk) {
      std::cout << "    hf: " << nlohmann::json(detokenize(refGreedy)).dump()
                << "\n";
      failures++;
    }
  }

  std::cout << "\n" << (failures ? "FAILED" : "ALL PASSED") << " ("
            << failures << " failing checks)\n";
  return failures ? 1 : 0;
}
