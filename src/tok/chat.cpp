#include "tok/chat.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ms::chat {

using json::Value;

namespace {

const char* kUser = "<｜User｜>";
const char* kAssistant = "<｜Assistant｜>";
const char* kSystem = "<｜System｜>";
const char* kLatestReminder = "<｜latest_reminder｜>";
const char* kImage = "<｜deepseek_image｜>";
constexpr int kMaxBlockDepth = 32;

struct Err : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string str_of(const Value& v) {
  if (v.is_string()) return v.str();
  if (v.is_null()) return "";
  return v.dump();
}

bool contains(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

size_t count_occurrences(std::string_view s, std::string_view sub) {
  if (sub.empty()) return 0;
  size_t count = 0;
  size_t pos = 0;
  while ((pos = s.find(sub, pos)) != std::string_view::npos) {
    count++;
    pos += sub.size();
  }
  return count;
}

bool is_valid_role(std::string_view role) {
  return role == "system" || role == "user" || role == "assistant" || role == "tool" || role == "latest_reminder";
}

struct KeyHash {
  uint64_t seed = 0;
  KeyHash() = default;
  explicit KeyHash(uint64_t s) : seed(s) {}
  size_t operator()(std::string_view s) const noexcept {
    uint64_t h = 1469598103934665603ull ^ seed;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    h ^= seed;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (size_t)h;
  }
};

inline uint64_t next_hash_seed() {
  thread_local uint64_t state = [] {
    std::random_device rd;
    uint64_t a = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    uint64_t b = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    return a ^ (b * 0x9e3779b97f4a7c15ull);
  }();
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

bool value_contains_token(const Value& v, std::string_view tok) {
  if (v.is_string()) return v.str().find(tok) != std::string::npos;
  if (v.is_array()) {
    for (const Value& el : v.arr())
      if (value_contains_token(el, tok)) return true;
    return false;
  }
  if (v.is_object()) {
    for (const auto& [k, val] : v.obj()) {
      if (k.find(tok) != std::string::npos) return true;
      if (value_contains_token(val, tok)) return true;
    }
    return false;
  }
  return false;
}

std::string join(const std::vector<std::string>& parts, const char* sep) {
  std::string out;
  for (size_t i = 0; i < parts.size(); i++) {
    if (i) out += sep;
    out += parts[i];
  }
  return out;
}

const std::string& role_of(const Value& m) {
  static const std::string empty;
  const Value* r = m.find("role");
  return r && r->is_string() ? r->str() : empty;
}

// ---- tool names ----
std::pair<Value, std::string> split_tool_name(const std::string& name, const Value& ns_in) {
  Value ns = ns_in;
  std::string bare = name;
  size_t p = name.find("::");
  if (p != std::string::npos) {
    std::string prefix = name.substr(0, p);
    if (!ns.is_null() && !(ns.is_string() && ns.str() == prefix))
      throw Err("Conflicting tool namespaces: " + str_of(ns) + " != " + prefix);
    ns = Value(prefix);
    bare = name.substr(p + 2);
  }
  if (bare.find("::") != std::string::npos) throw Err("Tool name must not contain '::': " + bare);
  if (ns.is_string() && ns.str().find("::") != std::string::npos)
    throw Err("Tool namespace must not contain '::': " + ns.str());
  return {ns, bare};
}

std::string tool_name_for_encoding(const Value& tool) {
  Value ns = tool["namespace"];
  if (ns.is_object()) ns = ns["name"];
  auto [n2, name] = split_tool_name(str_of(tool["name"]), ns);
  return n2.is_null() ? name : str_of(n2) + "::" + name;
}

Value tools_from_openai_format(const Value& tools) {
  if (!tools.is_array()) throw Err("tools must be an array");
  Value fns = Value::array();
  for (const Value& tool : tools.arr()) {
    if (!tool.is_object()) throw Err("tool definition must be an object");
    Value fn = tool.has("function") ? tool["function"] : tool;  // template also accepts bare definitions
    if (!fn.is_object()) throw Err("tool definition must be an object");
    if (tool.has("function") && !tool["namespace"].is_null()) fn.set("namespace", tool["namespace"]);
    fn.set("name", Value(tool_name_for_encoding(fn)));
    Value ns = fn["namespace"];
    fn.erase("namespace");
    if (ns.is_object() && ns["description"].truthy())
      fn.set("description", Value(str_of(ns["description"]) + "\n" + str_of(fn["description"])));
    fns.push_back(std::move(fn));
  }
  return fns;
}

std::string render_tools(const Value& fns) {
  std::vector<std::string> schemas;
  for (const Value& f : fns.arr()) schemas.push_back(f.dump());
  std::string s =
      "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
      "writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke "
      "name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" "
      "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke "
      "name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified "
      "as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in "
      "JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST "
      "output your complete reasoning inside <think>...</think> BEFORE any tool calls or final "
      "response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available "
      "Tool Schemas\n\n";
  s += join(schemas, "\n");
  s += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
  return s;
}

// OpenAI tool_calls -> internal {name, arguments, namespace?}
Value tool_calls_from_openai_format(const Value& tcs) {
  if (!tcs.is_array()) throw Err("tool_calls must be an array");
  Value calls = Value::array();
  for (const Value& tc : tcs.arr()) {
    if (!tc.is_object()) throw Err("tool_call must be an object");
    const Value& fn = tc.has("function") ? tc["function"] : tc;
    if (!fn.is_object()) throw Err("tool_call function must be an object");
    Value ns = tc["namespace"].truthy() ? tc["namespace"] : fn["namespace"];
    auto [n2, name] = split_tool_name(str_of(fn["name"]), ns.truthy() ? ns : Value());
    Value call = Value::object();
    call.set("name", Value(name));
    call.set("arguments", fn["arguments"]);
    if (!n2.is_null()) call.set("namespace", n2);
    calls.push_back(std::move(call));
  }
  return calls;
}

std::string encode_arguments_to_dsml(const Value& call) {
  Value args = call["arguments"];
  if (!args.is_object()) {
    for (int k = 0; k < 2; k++) {  // tolerate JSON strings, including double-encoded ones
      if (!args.is_string()) break;
      Value parsed;
      if (!json::parse(args.str(), parsed)) break;
      args = std::move(parsed);
    }
    if (!args.is_object()) {
      Value w = Value::object();
      w.set("arguments", call["arguments"]);
      args = std::move(w);
    }
  }
  std::vector<std::string> lines;
  for (const auto& [k, v] : args.obj()) {
    std::string line = std::string("<") + kDsml + " parameter name=\"" + k + "\" string=\"" +
                       (v.is_string() ? "true" : "false") + "\">" + (v.is_string() ? v.str() : v.dump()) + "</" +
                       kDsml + " parameter>";
    lines.push_back(std::move(line));
  }
  return join(lines, "\n");
}

// ---- preprocessing (encoding.py: merge_tool_messages, sort_tool_results_by_call_order, process_image_messages)
Value text_block(const std::string& t) {
  Value b = Value::object();
  b.set("type", Value("text"));
  b.set("text", Value(t));
  return b;
}

std::vector<Value> merge_tool_messages(Value&& messages) {
  std::vector<Value> merged;
  merged.reserve(messages.arr().size());
  bool back_is_mergeable_user = false;
  bool back_has_task = false;
  Value* back_blocks = nullptr;
  for (Value& m0 : messages.arr()) {
    if (!m0.is_object()) throw Err("message must be an object");
    if (!m0["tools"].is_null() && !m0["tools"].is_array()) throw Err("tools must be an array");
    if (!m0["tool_calls"].is_null() && !m0["tool_calls"].is_array()) throw Err("tool_calls must be an array");
    if (!m0["content_blocks"].is_null() && !m0["content_blocks"].is_array())
      throw Err("content_blocks must be an array");
    Value msg = std::move(m0);
    const std::string role = role_of(msg);
    if (role == "tool") {
      Value* cb_ptr = msg.find("content_blocks");
      Value* content_ptr = msg.find("content");
      const bool content_is_str = content_ptr && content_ptr->is_string();
      Value content;
      if (cb_ptr && cb_ptr->is_array() && !cb_ptr->arr().empty() && !content_is_str) {
        content = std::move(*cb_ptr);
      } else if (content_ptr) {
        content = std::move(*content_ptr);
      } else {
        content = Value("");
      }
      Value tb = Value::object();
      tb.set("type", Value("tool_result"));
      Value* tcid_ptr = msg.find("tool_call_id");
      tb.set("tool_use_id", tcid_ptr ? std::move(*tcid_ptr) : Value(""));
      tb.set("content", std::move(content));
      if (back_is_mergeable_user) {
        back_blocks->push_back(std::move(tb));
      } else {
        Value u = Value::object();
        u.set("role", Value("user"));
        Value blocks = Value::array();
        blocks.push_back(std::move(tb));
        u.set("content_blocks", std::move(blocks));
        merged.push_back(std::move(u));
        back_is_mergeable_user = true;
        back_has_task = false;
        back_blocks = merged.back().find("content_blocks");
      }
    } else if (role == "user") {
      Value* cb_ptr = msg.find("content_blocks");
      Value blocks;
      if (cb_ptr && !cb_ptr->is_null()) {
        blocks = std::move(*cb_ptr);
      } else {
        Value* content_ptr = msg.find("content");
        if (content_ptr && content_ptr->is_array()) {
          blocks = std::move(*content_ptr);
        } else {
          blocks = Value::array();
          blocks.push_back(text_block(content_ptr ? str_of(*content_ptr) : ""));
        }
      }
      msg.erase("content");
      for (const Value& b : blocks.arr())
        if (!b.is_object()) throw Err("content block must be an object");
      if (back_is_mergeable_user && !back_has_task) {
        for (Value& b : blocks.arr()) back_blocks->push_back(std::move(b));
      } else {
        msg.set("content_blocks", std::move(blocks));
        merged.push_back(std::move(msg));
        back_is_mergeable_user = true;
        back_has_task = !merged.back()["task"].is_null();
        back_blocks = merged.back().find("content_blocks");
      }
    } else {
      merged.push_back(std::move(msg));
      back_is_mergeable_user = false;
      back_has_task = false;
      back_blocks = nullptr;
    }
  }
  return merged;
}

void sort_tool_results(std::vector<Value>& msgs) {
  std::unordered_map<std::string_view, int, KeyHash> order(0, KeyHash(next_hash_seed()));  // last assistant's tool_call ids (last duplicate wins)
  std::deque<std::string> owned_ids;                // backing storage for rare non-string IDs
  auto id_view = [&](const Value& v) -> std::string_view {
    if (v.is_string()) return v.str();
    if (v.is_null()) return {};
    owned_ids.push_back(v.dump());
    return owned_ids.back();
  };
  for (Value& m : msgs) {
    const std::string& role = role_of(m);
    if (role == "assistant") {
      const Value& tcs = m["tool_calls"];
      if (!tcs.is_null() && !tcs.is_array()) throw Err("tool_calls must be an array");
      if (tcs.is_array() && !tcs.arr().empty()) {
        order.clear();
        owned_ids.clear();
        order.reserve(tcs.arr().size());
        int idx = 0;
        for (const Value& tc : tcs.arr()) {
          if (!tc.is_object()) throw Err("tool_call must be an object");
          std::string_view id = id_view(tc["id"]);
          if (id.empty()) id = id_view(tc["function"]["id"]);
          if (!id.empty()) order[id] = idx;
          idx++;
        }
      }
    } else if (role == "user") {
      Value* blocks = m.find("content_blocks");
      if (blocks && !blocks->is_null() && !blocks->is_array()) throw Err("content_blocks must be an array");
      if (blocks && blocks->is_array() && !blocks->arr().empty()) {
        auto& arr = blocks->arr();
        std::vector<size_t> tool_pos;
        for (size_t i = 0; i < arr.size(); i++) {
          const Value& b = arr[i];
          if (!b.is_object()) throw Err("content block must be an object");
          const Value& tv = b["type"];
          const bool is_tr = tv.is_string() ? (tv.str() == "tool_result") : (str_of(tv) == "tool_result");
          if (is_tr) tool_pos.push_back(i);
        }
        if (tool_pos.size() > 1 && !order.empty()) {
          std::vector<std::pair<int, Value>> tool_blocks;
          tool_blocks.reserve(tool_pos.size());
          for (size_t pos : tool_pos) {
            Value& b = arr[pos];
            int k = 0;
            if (const Value* uid = b.find("tool_use_id")) {
              if (uid->is_string()) {
                auto it = order.find(std::string_view(uid->str()));
                if (it != order.end()) k = it->second;
              } else if (!uid->is_null()) {
                std::string s = str_of(*uid);
                auto it = order.find(std::string_view(s));
                if (it != order.end()) k = it->second;
              }
            }
            tool_blocks.emplace_back(k, std::move(b));
          }
          std::stable_sort(tool_blocks.begin(), tool_blocks.end(),
                           [](const auto& a, const auto& b) { return a.first < b.first; });
          for (size_t i = 0; i < tool_pos.size(); i++) {
            arr[tool_pos[i]] = std::move(tool_blocks[i].second);
          }
        }
      }
    }
  }
}

void process_image_blocks(Value& blocks, std::vector<Value>* imgs_out, size_t& extracted_images, int depth = 0) {
  if (!blocks.is_array()) throw Err("content_blocks must be an array");
  if (depth > kMaxBlockDepth) throw Err("content_blocks nesting too deep");
  const bool allow_images = (depth <= 1);
  for (Value& b : blocks.arr()) {
    if (!b.is_object()) throw Err("content block must be an object");
    const Value& tv = b["type"];
    const std::string type = tv.is_string() ? tv.str() : str_of(tv);
    if (contains(type, kImage))
      throw Err("Content block type contains image special token <｜deepseek_image｜>.");
    if (type == "image" || type == "image_url") {
      if (allow_images) {
        if (imgs_out) imgs_out->push_back(std::move(b));
        extracted_images++;
        b = text_block(kImage);
      } else if (value_contains_token(b, kImage)) {
        throw Err("Nested tool_result image block contains image special token <｜deepseek_image｜>.");
      }
    } else if (type == "tool_result") {
      if (Value* c = b.find("content"); c && c->is_array()) {
        process_image_blocks(*c, imgs_out, extracted_images, depth + 1);
      } else if (c && value_contains_token(*c, kImage)) {
        throw Err("tool_result content contains image special token <｜deepseek_image｜>.");
      }
    } else if (type == "text") {
      if (value_contains_token(b["text"], kImage))
        throw Err("Text block contains image placeholder. Images should be separate content blocks.");
    }
  }
}

void validate_non_user_content_blocks(const Value& blocks, int depth = 0) {
  if (!blocks.is_array()) throw Err("content_blocks must be an array");
  if (depth > kMaxBlockDepth) throw Err("content_blocks nesting too deep");
  if (value_contains_token(blocks, kImage))
    throw Err("content_blocks contains image special token <｜deepseek_image｜>.");
  for (const Value& b : blocks.arr()) {
    if (!b.is_object()) throw Err("content block must be an object");
    const Value& tv = b["type"];
    const std::string type = tv.is_string() ? tv.str() : str_of(tv);
    if (type == "image" || type == "image_url")
      throw Err("Image blocks are only allowed in user messages.");
    if (type == "tool_result") {
      if (const Value* c = b.find("content"); c && c->is_array()) {
        validate_non_user_content_blocks(*c, depth + 1);
      }
    }
  }
}

void validate_no_image_tokens(const Value& m) {
  if (!m.is_object()) throw Err("message must be an object");
  const std::string& role = role_of(m);
  if (!is_valid_role(role)) throw Err("Unknown role: " + role);
  const Value& content = m["content"];
  const Value& content_blocks = m["content_blocks"];
  const bool has_content = !content.is_null();
  const bool has_content_blocks = !content_blocks.is_null();
  if (has_content && has_content_blocks)
    throw Err("Message cannot specify both content and content_blocks.");
  const bool scan_array_content = (role != "user") || m.has("content_blocks");
  if (has_content && (!content.is_array() || scan_array_content) && value_contains_token(content, kImage))
    throw Err("Message content contains image special token <｜deepseek_image｜>. Images should be image blocks.");
  for (const char* k : {"reasoning_content", "thinking"}) {
    const Value& v = m[k];
    if (!v.is_null() && value_contains_token(v, kImage))
      throw Err("reasoning_content contains image special token");
  }
  for (const char* k : {"tools", "response_format", "tool_calls"}) {
    const Value& v = m[k];
    if (!v.is_null() && value_contains_token(v, kImage))
      throw Err(std::string(k) + " contains image special token <｜deepseek_image｜>.");
  }
}

void process_image_messages(std::vector<Value>& msgs, std::vector<Value>* imgs_out, size_t& extracted_images) {
  if (imgs_out) imgs_out->clear();
  extracted_images = 0;
  for (Value& m : msgs) {
    const std::string& role = role_of(m);
    if (role != "user") {
      if (const Value* cb = m.find("content_blocks"); cb && !cb->is_null()) {
        validate_non_user_content_blocks(*cb);
      }
      continue;
    }
    if (Value* c = m.find("content"); c && c->is_array() && !m.has("content_blocks")) {
      Value moved = std::move(*c);
      m.erase("content");
      m.set("content_blocks", std::move(moved));
    }
    Value* cb = m.find("content_blocks");
    if (cb && !cb->is_null() && !cb->is_array()) throw Err("content_blocks must be an array");
    if (cb && cb->is_array() && !cb->arr().empty()) {
      process_image_blocks(*cb, imgs_out, extracted_images);
      if (!m["content"].is_string()) {
        std::vector<std::string> texts;
        for (const Value& b : cb->arr())
          if (b.is_object() && str_of(b["type"]) == "text") texts.push_back(str_of(b["text"]));
        m.set("content", Value(join(texts, "\n\n")));
      }
    }
  }
}

// ---- rendering ----
// Intentionally extends reference/encoding/encoding.py:L731-L740 for OpenAI single-system and
// system-assistant compatibility: treat a leading `system` message (index == 0) as a user-like
// turn when it is terminal or immediately followed by `assistant`, while keeping it silent before
// `latest_reminder`, `user`, or another `system` message so reference vectors stay byte-exact.
bool is_leading_system_turn(const std::vector<Value>& msgs, size_t index) {
  if (index != 0 || role_of(msgs[0]) != "system") return false;
  return msgs.size() == 1 || role_of(msgs[1]) == "assistant";
}

int find_last_user_index(const std::vector<Value>& msgs) {
  for (int i = (int)msgs.size() - 1; i >= 0; i--) {
    const std::string& role = role_of(msgs[(size_t)i]);
    if (role == "user" || (role == "system" && (i > 0 || is_leading_system_turn(msgs, (size_t)i)))) {
      const Value& cb = msgs[(size_t)i]["content_blocks"];
      if (cb.is_array() && !cb.arr().empty()) {
        bool any = false;
        for (const Value& b : cb.arr()) {
          std::string t = str_of(b["type"]);
          if (t == "text" || t == "image" || t == "image_url") any = true;
        }
        if (!any) continue;
      }
      return i;
    }
  }
  return -1;
}

const Value& reasoning_of(const Value& m) {
  const Value& rc = m["reasoning_content"];
  return rc.is_null() ? m["thinking"] : rc;
}

std::string task_token(const std::string& task) {
  static const std::pair<const char*, const char*> kTasks[] = {
      {"action", "<｜action｜>"}, {"query", "<｜query｜>"}, {"authority", "<｜authority｜>"},
      {"domain", "<｜domain｜>"}, {"title", "<｜title｜>"},  {"read_url", "<｜read_url｜>"}};
  for (auto& [k, v] : kTasks)
    if (task == k) return v;
  throw Err("Invalid task: '" + task + "'");
}

std::string render_message(size_t index, const std::vector<Value>& msgs, int last_user, bool thinking,
                           bool drop_thinking, int budget, bool add_generation_prompt) {
  const Value& msg = msgs[index];
  const std::string role = role_of(msg);
  std::string prompt;
  const bool effort_prompt = index == 0 && thinking;
  if (index == 0 && (effort_prompt || role == "system")) prompt += kSystem;
  if (effort_prompt)
    prompt += "Reasoning Effort: " + std::to_string(budget) +
              " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

  if (role == "system") {
    if (index > 0) prompt += kSystem;
    prompt += str_of(msg["content"]);
    const Value& tools = msg["tools"];
    if (!tools.is_null() && !tools.is_array()) throw Err("tools must be an array");
    if (tools.is_array() && !tools.arr().empty()) prompt += "\n\n" + render_tools(tools_from_openai_format(tools));
    if (msg["response_format"].truthy())
      prompt += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" +
                msg["response_format"].dump();
  } else if (role == "user") {
    prompt += kUser;
    const Value& cb = msg["content_blocks"];
    if (!cb.is_null() && !cb.is_array()) throw Err("content_blocks must be an array");
    if (cb.is_array() && !cb.arr().empty()) {
      std::vector<std::string> parts;
      for (const Value& b : cb.arr()) {
        std::string type = str_of(b["type"]);
        if (type == "text") {
          parts.push_back(str_of(b["text"]));
        } else if (type == "tool_result") {
          const Value& tc = b["content"];
          std::string tcs;
          if (tc.is_array()) {
            std::vector<std::string> sub;
            for (const Value& s : tc.arr()) {
              if (str_of(s["type"]) == "text") sub.push_back(str_of(s["text"]));
              else sub.push_back("[Unsupported " + str_of(s["type"]) + "]");
            }
            tcs = join(sub, "\n\n");
          } else {
            tcs = str_of(tc);
          }
          parts.push_back("<tool_result>" + tcs + "</tool_result>");
        } else {
          parts.push_back("[Unsupported " + type + "]");
        }
      }
      prompt += join(parts, "\n\n");
    } else {
      prompt += str_of(msg["content"]);
    }
  } else if (role == "latest_reminder") {
    prompt += kLatestReminder + str_of(msg["content"]);
  } else if (role == "tool") {
    throw Err("tool messages must be merged into user messages");
  } else if (role == "assistant") {
    std::string thinking_part, tc_content;
    const Value& tcs = msg["tool_calls"];
    if (!tcs.is_null() && !tcs.is_array()) throw Err("tool_calls must be an array");
    if (tcs.is_array() && !tcs.arr().empty()) {
      Value calls = tool_calls_from_openai_format(tcs);
      std::vector<std::string> tcl;
      for (const Value& tc : calls.arr())
        tcl.push_back(std::string("<") + kDsml + " invoke name=\"" + tool_name_for_encoding(tc) + "\">\n" +
                      encode_arguments_to_dsml(tc) + "\n</" + kDsml + " invoke>");
      tc_content += std::string("\n\n<") + kDsml + " calls>\n" + join(tcl, "\n") + "\n</" + kDsml + " calls>";
      if (contains(tc_content, kImage))
        throw Err("tool_calls contains image special token <｜deepseek_image｜>.");
    }
    const bool prev_has_task = index >= 1 && !msgs[index - 1]["task"].is_null();
    if (thinking && !prev_has_task) {
      if (!drop_thinking || (int)index > last_user) thinking_part = str_of(reasoning_of(msg)) + kThinkEnd;
    }
    prompt += thinking_part + str_of(msg["content"]) + tc_content;
    if (!msg["wo_eos"].truthy()) prompt += kEos;
  } else {
    throw Err("Unknown role: " + role);
  }

  // transition tokens
  if (index + 1 < msgs.size()) {
    const std::string& next = role_of(msgs[index + 1]);
    if (next != "assistant" && next != "latest_reminder") return prompt;
  }
  const Value& task = msg["task"];
  if (!task.is_null()) {
    std::string t = str_of(task);
    std::string tok = task_token(t);
    if (t != "action") {
      prompt += tok;
    } else {
      prompt += kAssistant;
      prompt += thinking ? kThinkStart : kThinkEnd;
      prompt += tok;
    }
  } else if (role == "user" || (role == "system" && (index > 0 || is_leading_system_turn(msgs, index)))) {
    const bool is_last = index + 1 == msgs.size();
    if (!is_last || add_generation_prompt) {
      prompt += kAssistant;
      if (!drop_thinking && thinking) prompt += kThinkStart;
      else if (drop_thinking && thinking && (int)index >= last_user) prompt += kThinkStart;
      else prompt += kThinkEnd;
    }
  }
  return prompt;
}

void drop_thinking_messages(std::vector<Value>& msgs) {
  const int last_user = find_last_user_index(msgs);
  size_t w = 0;
  for (size_t i = 0; i < msgs.size(); i++) {
    const std::string& role = role_of(msgs[i]);
    if (role == "user" || role == "system" || role == "tool" || role == "latest_reminder" ||
        role == "direct_search_results" || (int)i >= last_user) {
      if (w != i) msgs[w] = std::move(msgs[i]);
      w++;
    } else if (role == "assistant") {
      msgs[i].erase("reasoning_content");
      msgs[i].erase("thinking");
      if (w != i) msgs[w] = std::move(msgs[i]);
      w++;
    }
  }
  msgs.resize(w);
}

Options resolve_request_options(const Value& body) {
  Options opt;
  const Value& kw = body["chat_template_kwargs"];
  auto get = [&](const char* k) -> const Value& {
    const Value& v = kw[k];
    return v.is_null() ? body[k] : v;
  };
  const Value& tm = get("thinking_mode");
  const Value& et = get("enable_thinking");
  const Value& th = get("thinking");
  opt.reasoning_effort = get("reasoning_effort");
  if (tm.is_string()) opt.thinking_mode = tm.str();
  else if (et.is_bool()) opt.thinking_mode = et.as_bool() ? "thinking" : "chat";
  else if (th.is_bool()) opt.thinking_mode = th.as_bool() ? "thinking" : "chat";
  else if (opt.reasoning_effort.is_string() && opt.reasoning_effort.str() == "none") opt.thinking_mode = "chat";
  if (get("drop_thinking").is_bool()) opt.drop_thinking = get("drop_thinking").as_bool();
  if (get("add_generation_prompt").is_bool()) opt.add_generation_prompt = get("add_generation_prompt").as_bool();
  return opt;
}

}  // namespace

int effort_budget(const Value& e) {
  if (e.is_null()) return 75;
  if (e.is_string()) {
    const std::string& s = e.str();
    if (s == "none") return 75;
    if (s == "minimal" || s == "low") return 50;
    if (s == "medium" || s == "high" || s == "xhigh") return 75;
    if (s == "max") return 100;
    return -1;
  }
  if (e.is_int()) {
    long long v = e.as_int();
    return (v >= 1 && v <= 100) ? (int)v : -1;
  }
  return -1;
}

bool format(Value&& messages, Value&& tools, Value&& response_format, const Options& opt,
            std::string& out, std::string* err, std::vector<Value>* images_out) {
  try {
    if (!messages.is_array()) throw Err("messages must be an array");
    if (messages.arr().empty()) throw Err("messages must not be empty");
    if (!tools.is_null() && !tools.is_array()) throw Err("tools must be an array");
    if (!tools.is_null() && value_contains_token(tools, kImage))
      throw Err("tools contains image special token <｜deepseek_image｜>.");
    if (!response_format.is_null() && value_contains_token(response_format, kImage))
      throw Err("response_format contains image special token <｜deepseek_image｜>.");
    if (opt.thinking_mode != "thinking" && opt.thinking_mode != "chat")
      throw Err("Invalid thinking_mode `" + opt.thinking_mode + "`, should be \"chat\" or \"thinking\"");
    const int budget = effort_budget(opt.reasoning_effort);
    if (budget < 0)
      throw Err("Invalid reasoning effort: " + str_of(opt.reasoning_effort) +
                ", should be int within [1,100] or one of \"low\", \"medium\", \"high\", \"max\"");
    const bool thinking = opt.thinking_mode == "thinking";

    for (const Value& m : messages.arr()) validate_no_image_tokens(m);
    std::vector<Value> msgs = merge_tool_messages(std::move(messages));
    // top-level tools / response_format -> leading system message (GGUF template behaviour)
    const bool has_tools = tools.is_array() && !tools.arr().empty();
    if (has_tools || response_format.truthy()) {
      if (msgs.empty() || role_of(msgs[0]) != "system") {
        Value sys = Value::object();
        sys.set("role", Value("system"));
        sys.set("content", Value(""));
        msgs.insert(msgs.begin(), std::move(sys));
      }
      if (has_tools && !(msgs[0]["tools"].is_array() && !msgs[0]["tools"].arr().empty()))
        msgs[0].set("tools", std::move(tools));
      if (response_format.truthy() && !msgs[0]["response_format"].truthy())
        msgs[0].set("response_format", std::move(response_format));
    }
    sort_tool_results(msgs);
    size_t extracted_images = 0;
    process_image_messages(msgs, images_out, extracted_images);

    out.clear();
    if (opt.add_bos) out += kBos;
    bool drop = opt.drop_thinking;
    for (const Value& m : msgs)
      if (m["tools"].is_array() && !m["tools"].arr().empty()) drop = false;
    if (thinking && drop) drop_thinking_messages(msgs);
    const int last_user = find_last_user_index(msgs);
    for (size_t i = 0; i < msgs.size(); i++)
      out += render_message(i, msgs, last_user, thinking, drop, budget, opt.add_generation_prompt);
    const size_t rendered_images = count_occurrences(out, kImage);
    if (rendered_images != extracted_images || (images_out && rendered_images != images_out->size())) {
      throw Err("Rendered image placeholder count (" + std::to_string(rendered_images) +
                ") does not match extracted image count (" + std::to_string(extracted_images) + ")");
    }
    return true;
  } catch (const std::exception& e) {
    out.clear();
    if (images_out) images_out->clear();
    if (err) *err = e.what();
    return false;
  }
}

bool format(const Value& messages, const Value& tools, const Value& response_format, const Options& opt,
            std::string& out, std::string* err, std::vector<Value>* images_out) {
  Value m = messages;
  Value t = tools;
  Value rf = response_format;
  return format(std::move(m), std::move(t), std::move(rf), opt, out, err, images_out);
}

bool format_request(const Value& body, std::string& out, std::string* err, Options* resolved,
                    std::vector<Value>* images_out) {
  Options opt = resolve_request_options(body);
  if (resolved) *resolved = opt;
  return format(body["messages"], body["tools"], body["response_format"], opt, out, err, images_out);
}

bool format_request(Value&& body, std::string& out, std::string* err, Options* resolved,
                    std::vector<Value>* images_out) {
  Options opt = resolve_request_options(body);
  if (resolved) *resolved = opt;
  auto take = [&](std::string_view k) -> Value {
    if (Value* p = body.find(k)) return std::move(*p);
    return Value();
  };
  Value messages = take("messages");
  Value tools = take("tools");
  Value response_format = take("response_format");
  return format(std::move(messages), std::move(tools), std::move(response_format), opt, out, err, images_out);
}

// ---------------------------------------------------------------------------------------------------------------
// Reply parsing (inverse of the assistant rendering; mirrors encoding.py parse_message_from_completion_text)
// ---------------------------------------------------------------------------------------------------------------

namespace {
bool parse_tool_calls(std::string_view text, Value& calls) {
  const std::string calls_end = std::string("</") + kDsml + " calls>";
  const std::string invoke_start = std::string("<") + kDsml + " invoke";
  const std::string invoke_end = std::string("</") + kDsml + " invoke>";
  const std::string param_start = std::string("<") + kDsml + " parameter";
  const std::string param_end = std::string("</") + kDsml + " parameter>";
  size_t i = 0;
  auto skip_nl = [&]() { while (i < text.size() && text[i] == '\n') i++; };
  while (true) {
    skip_nl();
    if (text.compare(i, calls_end.size(), calls_end) == 0) return true;
    if (text.compare(i, invoke_start.size(), invoke_start) != 0) return false;
    i += invoke_start.size();
    const std::string name_pfx = " name=\"";
    if (text.compare(i, name_pfx.size(), name_pfx) != 0) return false;
    i += name_pfx.size();
    size_t q = text.find("\">", i);
    if (q == std::string_view::npos) return false;
    std::string name(text.substr(i, q - i));
    i = q + 2;
    std::string args = "{";
    bool first = true;
    while (true) {
      skip_nl();
      if (text.compare(i, invoke_end.size(), invoke_end) == 0) { i += invoke_end.size(); break; }
      if (text.compare(i, param_start.size(), param_start) != 0) return false;
      i += param_start.size();
      if (text.compare(i, name_pfx.size(), name_pfx) != 0) return false;
      i += name_pfx.size();
      size_t q2 = text.find('"', i);
      if (q2 == std::string_view::npos) return false;
      std::string pname(text.substr(i, q2 - i));
      i = q2 + 1;
      const std::string s_true = " string=\"true\">", s_false = " string=\"false\">";
      bool is_str;
      if (text.compare(i, s_true.size(), s_true) == 0) { is_str = true; i += s_true.size(); }
      else if (text.compare(i, s_false.size(), s_false) == 0) { is_str = false; i += s_false.size(); }
      else return false;
      size_t q3 = text.find(param_end, i);
      if (q3 == std::string_view::npos) return false;
      std::string val(text.substr(i, q3 - i));
      i = q3 + param_end.size();
      if (!first) args += ", ";
      first = false;
      json::dump_string(args, pname);
      args += ": ";
      if (is_str) {
        json::dump_string(args, val);
      } else {
        Value parsed_val;
        if (!json::parse(val, parsed_val)) return false;
        parsed_val.dump_to(args);
      }
    }
    args += "}";
    Value call = Value::object();
    call.set("type", Value("function"));
    Value fn = Value::object();
    fn.set("name", Value(name));
    fn.set("arguments", Value(args));
    call.set("function", std::move(fn));
    calls.push_back(std::move(call));
  }
}
}  // namespace

Reply parse_reply(std::string_view text, bool thinking) {
  Reply r;
  size_t i = 0;
  if (thinking) {
    // the prompt already ends with <think>; tolerate a repeated one
    if (text.substr(0, 7) == kThinkStart) i = 7;
    size_t e = text.find(kThinkEnd, i);
    if (e == std::string_view::npos) { r.reasoning = std::string(text.substr(i)); return r; }
    r.reasoning = std::string(text.substr(i, e - i));
    i = e + 8;
  }
  std::string_view rest = text.substr(i);
  size_t eos = rest.find(kEos);
  if (eos != std::string_view::npos) rest = rest.substr(0, eos);
  const std::string tc_start = std::string("\n\n<") + kDsml + " calls>";
  size_t t = rest.find(tc_start);
  if (t != std::string_view::npos) {
    Value calls = Value::array();
    if (parse_tool_calls(rest.substr(t + tc_start.size()), calls)) {
      r.content = std::string(rest.substr(0, t));
      r.tool_calls = std::move(calls);
      return r;
    }
  }
  r.content = std::string(rest);
  return r;
}

}  // namespace ms::chat
