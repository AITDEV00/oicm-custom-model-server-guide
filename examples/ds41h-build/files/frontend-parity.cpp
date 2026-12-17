#include "common/json.h"
#include "render/render.h"
#include "tokenizer/tokenizer.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

std::string read_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot read " + path);
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: frontend-parity CASES.json MODEL_DIR\n";
    return 2;
  }
  auto tokenizer = fe::Tokenizer::load(std::string(argv[2]) + "/tokenizer.json",
                                       std::string(argv[2]) + "/tokenizer_config.json");
  const fe::Json cases = fe::json_parse(read_file(argv[1]));
  if (!cases.is_array() || cases.empty()) throw std::runtime_error("invalid cases");
  fe::Json result = fe::Json::array();
  fe::RenderOptions options;
  options.max_model_len = 524288;
  options.max_token_id = tokenizer->max_token_id();
  for (const fe::Json& entry : cases.as_array()) {
    const auto& raw = entry.as_array();
    if (raw.size() != 3) throw std::runtime_error("invalid case tuple");
    fe::Json request = fe::Json::object();
    request.set("messages", raw[1]);
    request.set("model", "deepseek-ai/DeepSeek-V4.1-Flash");
    // OpenAI wire requests carry JSON-serialised function arguments, not a parsed dict.
    for (fe::Json& message : request.member("messages").as_array()) {
      if (!message["tool_calls"].is_array()) continue;
      for (fe::Json& call : message.member("tool_calls").as_array()) {
        fe::Json* arguments = call.member("function").get("arguments");
        if (arguments && (arguments->is_object() || arguments->is_array()))
          *arguments = fe::Json(fe::dumps_pydantic(*arguments));
      }
    }
    if (raw[2].contains("tools")) request.set("tools", raw[2]["tools"]);
    if (raw[2].contains("thinking")) {
      request.member("chat_template_kwargs").set("thinking", raw[2]["thinking"]);
    }
    const fe::ChatRender rendered = fe::render_chat(request, options);
    if (rendered.add_special_tokens) throw std::runtime_error("BOS was added twice");
    if (raw[1].as_array().back()["role"].as_string() == "tool") {
      std::cerr << "rendered tool continuation "
                << fe::dumps_compact(fe::Json::object({{"case", raw[0]}, {"prompt", rendered.prompt}})) << '\n';
    }
    if (tokenizer->encode(rendered.prompt) != tokenizer->encode_unchunked(rendered.prompt)) {
      throw std::runtime_error("chunked tokenizer mismatch");
    }
    fe::Json row = fe::Json::object();
    row.set("case", raw[0]);
    fe::JsonArray ids;
    for (int32_t id : tokenizer->encode(rendered.prompt)) {
      if (id < 0 || id > tokenizer->max_token_id()) throw std::runtime_error("token ID out of range");
      ids.emplace_back(id);
    }
    if (ids.empty()) throw std::runtime_error("empty production token collection");
    row.set("ids", std::move(ids));
    std::cerr << "C++ " << row["case"].as_string() << " " << row["ids"].size() << " tokens\n";
    result.push_back(std::move(row));
  }
  std::cout << fe::dumps_compact(result) << '\n';
  return 0;
}
