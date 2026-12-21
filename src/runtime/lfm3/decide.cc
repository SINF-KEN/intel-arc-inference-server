#include "runtime/lfm3/decide.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>

#include "audio/decode.h"
#include "audio/log_mel.h"
#include "audio/resample.h"
#include "runtime/lfm3/written.h"

namespace runtime::lfm3 {

using json = nlohmann::ordered_json;

namespace {

constexpr const char* kImStart = "<|im_start|>";
constexpr const char* kImEnd = "<|im_end|>";
// What the LFM3 templates write before a non-thinking answer: a reasoning block closed at once (d1 registers it for
// every LFM3 family; the other families' leads never reach this engine)
constexpr const char* kLead = "<think></think>";
constexpr const char* kQuestionHeader = "QUESTION:\n";
constexpr wchar_t kSpoken = 0xE000;   // a spoken question's place in its block until its clip's markup (media.SPOKEN)
constexpr wchar_t kBreak = 0x200B;   // after a special token's first character: it reads the same, no longer the token

nlohmann::json read_json(const std::string& path) {   // unordered: tokenizer.json's vocabulary is 128k keys
  std::ifstream f(path);
  if (!f) throw std::runtime_error("d1: cannot read " + path);
  return nlohmann::json::parse(f);
}

// ---------------------------------------------------------------------------------------------------------------- //
// Python's text of a JSON value

// repr(float): the shortest round trip, fixed between 1e-4 and 1e16, else d.ddde+XX
std::string repr_float(double v) {
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
  const std::string s(buf, r.ptr);
  const size_t e = s.find('e');
  std::string mant = s.substr(0, e), sign;
  if (mant[0] == '-') sign = "-", mant.erase(0, 1);
  std::string digits;
  for (char c : mant)
    if (c != '.') digits += c;
  const int decpt = std::stoi(s.substr(e + 1)) + 1;
  if (decpt > -4 && decpt <= 16) {
    if (decpt <= 0) return sign + "0." + std::string(size_t(-decpt), '0') + digits;
    if (size_t(decpt) >= digits.size()) return sign + digits + std::string(size_t(decpt) - digits.size(), '0') + ".0";
    return sign + digits.substr(0, size_t(decpt)) + "." + digits.substr(size_t(decpt));
  }
  const int x = decpt - 1;
  char exp[16];
  std::snprintf(exp, sizeof exp, "e%c%02d", x < 0 ? '-' : '+', std::abs(x));
  return sign + digits.substr(0, 1) + (digits.size() > 1 ? "." + digits.substr(1) : "") + exp;
}

// json.dumps of a string, ensure_ascii=False
std::string json_string(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else {
          out += char(c);
        }
    }
  }
  return out + "\"";
}

std::string number_text(const json& v) {
  if (v.is_number_integer()) return v.dump();
  return repr_float(v.get<double>());
}

// json.dumps(v, ensure_ascii=False, indent=2)
void dumps(const json& v, std::string& out, int depth) {
  const std::string in(size_t(2 * (depth + 1)), ' '), back(size_t(2 * depth), ' ');
  if (v.is_object()) {
    if (v.empty()) {
      out += "{}";
      return;
    }
    out += "{\n";
    bool first = true;
    for (const auto& [k, x] : v.items()) {
      out += (first ? "" : ",\n") + in + json_string(k) + ": ";
      dumps(x, out, depth + 1);
      first = false;
    }
    out += "\n" + back + "}";
  } else if (v.is_array()) {
    if (v.empty()) {
      out += "[]";
      return;
    }
    out += "[\n";
    for (size_t i = 0; i < v.size(); ++i) {
      out += (i ? ",\n" : "") + in;
      dumps(v[i], out, depth + 1);
    }
    out += "\n" + back + "]";
  } else if (v.is_string()) {
    out += json_string(v.get<std::string>());
  } else if (v.is_number()) {
    out += number_text(v);
  } else {
    out += v.dump();   // true, false, null
  }
}

bool printable(wchar_t c) {   // str.isprintable, near enough for the text of a question's own JSON
  return !(c < 0x20 || (c >= 0x7F && c <= 0xA0) || c == 0xAD || c == 0x1680 || (c >= 0x2000 && c <= 0x200F) ||
           (c >= 0x2028 && c <= 0x202F) || (c >= 0x205F && c <= 0x206F) || c == 0x3000 || c == 0xFEFF ||
           (c >= 0xD800 && c <= 0xF8FF) || (c >= 0xFFF9 && c <= 0xFFFB));
}

std::string repr_string(const std::string& s) {
  const std::wstring w = widen(s);
  const wchar_t q = w.find(L'\'') != std::wstring::npos && w.find(L'"') == std::wstring::npos ? L'"' : L'\'';
  std::wstring out(1, q);
  for (wchar_t c : w) {
    if (c == q || c == L'\\') {
      out += L'\\';
      out += c;
    } else if (c == L'\t') {
      out += L"\\t";
    } else if (c == L'\n') {
      out += L"\\n";
    } else if (c == L'\r') {
      out += L"\\r";
    } else if (!printable(c)) {
      char b[16];
      std::snprintf(b, sizeof b, c < 0x100 ? "\\x%02x" : c < 0x10000 ? "\\u%04x" : "\\U%08x", unsigned(c));
      out += widen(b);
    } else {
      out += c;
    }
  }
  return narrow(out + q);
}

std::string py_repr(const json& v);

// str(v) of the Python value json.loads gives
std::string py_str(const json& v) {
  if (v.is_string()) return v.get<std::string>();
  return py_repr(v);
}

std::string py_repr(const json& v) {
  if (v.is_string()) return repr_string(v.get<std::string>());
  if (v.is_null()) return "None";
  if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
  if (v.is_number()) return number_text(v);
  std::string out = v.is_array() ? "[" : "{";
  bool first = true;
  for (const auto& [k, x] : v.items()) {
    out += (first ? "" : ", ") + (v.is_object() ? repr_string(k) + ": " : "") + py_repr(x);
    first = false;
  }
  return out + (v.is_array() ? "]" : "}");
}

bool truthy(const json& v) {
  if (v.is_null()) return false;
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number()) return v.get<double>() != 0;
  if (v.is_string()) return !v.get_ref<const std::string&>().empty();
  return !v.empty();   // arrays, objects
}

std::string fmt_g(double v) {   // format(v, "g")
  char b[64];
  std::snprintf(b, sizeof b, "%g", v);
  return b;
}

bool is_alpha(wchar_t c) {   // str.isalpha of one character: the letters of the scripts option names come in
  if ((c >= L'a' && c <= L'z') || (c >= L'A' && c <= L'Z')) return true;
  return c == 0xAA || c == 0xB5 || c == 0xBA || (c >= 0xC0 && c <= 0x2AF && c != 0xD7 && c != 0xF7) ||
         (c >= 0x370 && c <= 0x3FF && c != 0x375 && c != 0x37E && c != 0x384 && c != 0x385 && c != 0x387) ||
         (c >= 0x400 && c <= 0x481) || (c >= 0x48A && c <= 0x52F) || (c >= 0x5D0 && c <= 0x5EA) ||
         (c >= 0x620 && c <= 0x64A) || (c >= 0x3041 && c <= 0x30FA) || (c >= 0x4E00 && c <= 0x9FFF) ||
         (c >= 0xAC00 && c <= 0xD7A3);
}

bool isclose(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(std::abs(a), std::abs(b)); }

// math.fsum: the correctly rounded sum (Shewchuk's partials, as Python adds them)
double fsum(const std::vector<double>& xs) {
  std::vector<double> partials;
  for (double x : xs) {
    size_t i = 0;
    for (double y : partials) {
      if (std::abs(x) < std::abs(y)) std::swap(x, y);
      const double hi = x + y, lo = y - (hi - x);
      if (lo != 0) partials[i++] = lo;
      x = hi;
    }
    partials.resize(i);
    partials.push_back(x);
  }
  if (partials.empty()) return 0;
  size_t n = partials.size();
  double hi = partials[--n], lo = 0;
  while (n > 0) {
    const double x = hi, y = partials[--n];
    hi = x + y;
    lo = y - (hi - x);
    if (lo != 0) break;
  }
  if (n > 0 && ((lo < 0 && partials[n - 1] < 0) || (lo > 0 && partials[n - 1] > 0))) {
    const double y = lo * 2, x = hi + y;
    if (y == x - hi) hi = x;
  }
  return hi;
}

std::vector<double> softmax(std::vector<double> scores) {   // prompt.probabilities: in order, as Python adds them
  const double m = *std::max_element(scores.begin(), scores.end());
  double total = 0;
  for (double& s : scores) total += (s = std::exp(s - m));
  for (double& s : scores) s /= total;
  return scores;
}

size_t argmax(const std::vector<double>& v) { return size_t(std::max_element(v.begin(), v.end()) - v.begin()); }

double bf16_value(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::wstring state_block(const json& state) {   // the json_only style: a string as it is, any other value dumped
  if (state.is_string()) return widen(state.get<std::string>()) + L"\n\n";
  std::string out;
  dumps(state, out, 0);
  return widen(out) + L"\n\n";
}

// json_spans.string_paths: each string value's span in the rendered JSON (quotes left out) and its RFC 6901 path
struct Paths {
  const std::wstring& t;
  std::vector<std::tuple<size_t, size_t, std::string>> out;

  size_t skip(size_t at) const {
    while (at < t.size() && is_space(t[at])) ++at;
    return at;
  }
  size_t string_end(size_t at) const {   // past the closing quote of the string opening at `at`
    for (size_t i = at + 1; i < t.size(); ++i) {
      if (t[i] == L'\\') ++i;
      else if (t[i] == L'"') return i + 1;
    }
    throw std::runtime_error("d1: an unterminated string in the rendered state");
  }
  size_t value(size_t at, const std::string& path) {
    at = skip(at);
    if (t[at] == L'{') {
      at = skip(at + 1);
      while (t[at] != L'}') {
        const size_t end = string_end(at);
        std::string key = json::parse(narrow(t.substr(at, end - at))).get<std::string>(), name;
        for (char c : key) name += c == '~' ? "~0" : c == '/' ? "~1" : std::string(1, c);
        at = skip(value(skip(end) + 1, path + "/" + name));
        if (t[at] == L',') at = skip(at + 1);
      }
      return at + 1;
    }
    if (t[at] == L'[') {
      at = skip(at + 1);
      for (size_t index = 0; t[at] != L']'; ++index) {
        at = skip(value(at, path + "/" + std::to_string(index)));
        if (t[at] == L',') at = skip(at + 1);
      }
      return at + 1;
    }
    if (t[at] == L'"') {
      const size_t end = string_end(at);
      out.emplace_back(at + 1, end - 1, path);
      return end;
    }
    while (at < t.size() && t[at] != L',' && t[at] != L']' && t[at] != L'}' && !is_space(t[at])) ++at;
    return at;
  }
};

// json_spans.json_text: a slice of a rendered JSON string as the characters it encodes, unchanged when it cuts an
// escape
std::string json_text(const std::wstring& escaped) {
  try {
    return json::parse("\"" + narrow(escaped) + "\"").get<std::string>();
  } catch (const json::exception&) {
    return narrow(escaped);
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------- //

Decider::Decider(const std::string& snapshot) : tok_(snapshot + "/tokenizer.json") {
  const nlohmann::json tc = read_json(snapshot + "/tokenizer_config.json");
  if (tc.contains("bos_token") && tc["bos_token"].is_string()) bos_ = tc["bos_token"].get<std::string>();
  for (const auto& t : read_json(snapshot + "/tokenizer.json").at("added_tokens")) {
    const std::wstring s = widen(t.at("content").get<std::string>());
    if (t.value("special", false) && s.size() > 1 && s.find(kBreak) == std::wstring::npos) specials_.push_back(s);
  }
  std::stable_sort(specials_.begin(), specials_.end(),
                   [](const auto& a, const auto& b) { return a.size() > b.size(); });
  const nlohmann::json config = read_json(snapshot + "/config.json");
  codes_ = config.value("d1_codes", 1);
  numbers_ = config.value("d1_numbers", false);
  const std::string attention = config.contains("d1_attention") && config["d1_attention"].is_string()
                                    ? config["d1_attention"].get<std::string>() : "causal";
  if (attention != "set")
    throw std::runtime_error("d1: d1_attention '" + attention + "': the engine's pass reads `set` only");
  set_size_ = config.value("d1_set_size", 4u);
  audio_ = config.contains("audio_encoder_config");
  if (audio_) {
    for (const char* t : {"<|vision_start|>", "<|audio|>", "<|vision_end|>"})
      if (!tok_.token_to_id(t)) throw std::runtime_error(std::string("d1: the tokenizer has no ") + t);
    audio_id_ = *tok_.token_to_id("<|audio|>");
  }
  if (set_size_ < 2 || set_size_ > 128) throw std::runtime_error("d1: d1_set_size must be between 2 and 128");
  const nlohmann::json cal = read_json(snapshot + "/calibration.json");
  temperature_ = cal.value("default", 1.0);
  for (const auto& [k, v] : cal.at("temperatures").items()) temperatures_[k] = v.get<double>();
  if (cal.contains("tables"))
    for (const auto& [k, v] : cal["tables"].items())
      for (const auto& knot : v) tables_[k].emplace_back(knot[0].get<double>(), knot[1].get<double>());
}

// prompt.plain / plain_offsets: every special token in `text` broken after its first character, again until none is
// left; `boundaries`: each character boundary of the result mapped to `text`'s
std::wstring Decider::plain(std::wstring_view text_in, std::vector<size_t>* boundaries) const {
  std::wstring text(text_in);
  if (boundaries) {
    boundaries->resize(text.size() + 1);
    for (size_t i = 0; i <= text.size(); ++i) (*boundaries)[i] = i;
  }
  for (;;) {
    std::vector<std::pair<size_t, size_t>> hits;   // start, length
    for (size_t p = 0; p < text.size();) {
      const auto it = std::find_if(specials_.begin(), specials_.end(),
                                   [&](const std::wstring& s) { return text.compare(p, s.size(), s) == 0; });
      if (it == specials_.end()) {
        ++p;
        continue;
      }
      hits.emplace_back(p, it->size());
      p += it->size();
    }
    if (hits.empty()) return text;
    if (boundaries)
      for (auto h = hits.rbegin(); h != hits.rend(); ++h)
        boundaries->insert(boundaries->begin() + long(h->first + 1), (*boundaries)[h->first + 1]);
    for (auto h = hits.rbegin(); h != hits.rend(); ++h) text.insert(h->first + 1, 1, kBreak);
  }
}

// prompt._ids: each text's id where it is one token, each id once
std::vector<uint32_t> Decider::single_ids(const std::vector<std::string>& texts) const {
  std::vector<uint32_t> out;
  for (const std::string& t : texts) {
    const std::vector<uint32_t> ids = tok_.encode(t, false);
    if (ids.size() == 1 && std::find(out.begin(), out.end(), ids[0]) == out.end()) out.push_back(ids[0]);
  }
  return out;
}

// prompt.aliases: each label's distinct single-token code - the labels themselves when they are letters, else A..Z,
// else the checkpoint's scheme (00.. or A..Z then AA, AB..); a code that is no single token (or one taken) gives way
// to the first free one of d1's fallback pool
std::vector<std::pair<std::string, uint32_t>> Decider::aliases(const std::vector<std::string>& labels) const {
  std::vector<std::string> codes;
  bool letters = !labels.empty();
  for (const std::string& l : labels) {
    const std::wstring s = strip(widen(l));
    letters = letters && s.size() == 1 && is_alpha(s[0]);
    codes.push_back(narrow(s));
  }
  const auto letter = [](size_t i) { return std::string(1, char('A' + i)); };
  if (!letters) {
    codes.clear();
    for (size_t i = 0; i < labels.size(); ++i) {
      if (labels.size() <= 26) codes.push_back(letter(i));
      else if (codes_ == 2) codes.push_back(i < 26 ? letter(i) : letter((i - 26) / 26) + letter((i - 26) % 26));
      else codes.push_back((i < 10 ? "0" : "") + std::to_string(i));
    }
  }
  std::vector<std::string> pool;
  for (size_t i = 0; i < 26; ++i) pool.push_back(letter(i));
  for (int i = 0; i < 100; ++i) pool.push_back((i < 10 ? "0" : "") + std::to_string(i));
  for (char c = 'a'; c <= 'z'; ++c) pool.emplace_back(1, c);
  for (int i = 0; i < 200; ++i) pool.push_back("#" + std::to_string(i));
  for (size_t a = 0; a < 26; ++a)
    for (size_t b = 0; b < 26; ++b) pool.push_back(letter(a) + letter(b));
  std::vector<std::pair<std::string, uint32_t>> out;
  std::set<uint32_t> used;
  const auto take = [&](const std::string& raw) {
    const std::vector<uint32_t> ids = tok_.encode(raw, false);
    if (ids.size() != 1 || used.contains(ids[0])) return false;
    out.emplace_back(raw, ids[0]);
    used.insert(ids[0]);
    return true;
  };
  for (const std::string& code : codes)
    if (!take(code) && !std::any_of(pool.begin(), pool.end(), take))
      throw Refused("no single-token code left for " + std::to_string(codes.size()) + " options");
  return out;
}

double Decider::through(const std::string& table, double value) const {   // calibration.through
  const auto it = tables_.find(table);
  if (it == tables_.end() || it->second.empty()) return value;
  const auto& k = it->second;
  const auto below = [](const auto& e, double v) { return e.first < v; };
  const size_t i = size_t(std::lower_bound(k.begin(), k.end(), value, below) - k.begin());
  if (i == 0) return k[0].second;
  if (i == k.size()) return k.back().second;
  const auto [a, pa] = k[i - 1];
  const auto [b, pb] = k[i];
  return pa + (value - a) * (pb - pa) / (b - a);
}

// ---------------------------------------------------------------------------------------------------------------- //
// questions

namespace {

std::string bucket_of(Question::Kind kind, size_t k) {   // calibration.bucket
  if (kind == Question::Noul) return "noul";
  if (kind == Question::Score) return "score:" + std::to_string(k);
  return k <= 3 ? "choice:small" : k <= 8 ? "choice:mid" : k <= 26 ? "choice:large" : "choice:inventory";
}

}  // namespace

Question Decider::question(const std::string& name, const json& q) const {
  const auto refuse = [&](const std::string& why) { return Refused("question '" + name + "': " + why); };
  if (!q.is_object())
    throw refuse(R"(a question is an object such as {"type": "noul", "instructions": "Is it urgent?"})");
  const json kind = q.contains("type") ? q["type"] : json(nullptr);
  const json said = q.contains("instructions") ? q["instructions"] : json(nullptr);
  const json criteria = q.contains("criteria") ? q["criteria"] : json(nullptr);
  const std::string type = kind.is_string() ? kind.get<std::string>() : "";
  if (type == "box" || type == "boxes")
    throw refuse("box and boxes read a picture; this server runs the model's text part only (no vision tower)");
  static const std::set<std::string> types = {"noul", "choice", "score", "text", "number", "date"};
  if (!types.contains(type))
    throw refuse(R"("type" is one of noul, choice, score, text, number, date, not )" + kind.dump());
  if (said.is_null() || (said.is_string() && strip(widen(said.get<std::string>())).empty()))
    throw refuse(R"("instructions" is the question as text)");
  const bool spoken = said.is_object() && said.contains("type") && said["type"].is_string() &&
                      std::set<std::string>{"image", "audio", "video", "input_audio"}.contains(said["type"].get<std::string>());
  if (type == "choice" && !(criteria.is_object() && !criteria.empty()))
    throw refuse(std::string(R"(a choice's "criteria" names the options: {"billing": "Charges and refunds", )"
                             R"("shipping": "Delivery"})") +
                 (criteria.is_array() ? "; a list of levels is a score" : ""));
  if (type == "score" && !(criteria.is_array() && criteria.size() >= 2 && criteria.size() <= 10 &&
                           std::ranges::all_of(criteria, [](const json& c) { return c.is_string(); })))
    throw refuse(R"(a score's "criteria" lists 2 to 10 levels, lowest first: ["Can wait", "Today", "Now"])");
  if (type == "noul" && !criteria.is_null() && !criteria.is_object())
    throw refuse(R"(a noul's "criteria", when given, is {"true": "what yes means", "false": "what no means"})");
  const bool multiple = q.contains("multiple") && truthy(q["multiple"]);
  if (multiple && type != "choice")
    throw refuse(R"("multiple" belongs to a choice: {"type": "choice", "multiple": true, "criteria": {...}})");
  if (q.contains("max")) throw refuse(R"("max" belongs to boxes, which this server does not read)");
  if (q.contains("step") && !q.contains("range"))
    throw refuse(R"("step" needs a "range": {"type": "number", "range": [0, 10], "step": 1})");
  const auto number = [](const json& v) { return v.is_number(); };
  if (q.contains("range") && !(type == "number" && q["range"].is_array() && q["range"].size() == 2 &&
                               std::ranges::all_of(q["range"], number)))
    throw refuse(R"(an estimate is {"type": "number", "range": [low, high]}, with an optional "step")");
  const json unit = q.contains("unit") ? q["unit"] : json(nullptr);
  if (!unit.is_null() && !unit.is_string()) throw refuse(R"("unit" is a string)");

  Question out;
  out.name = name, out.type = type, out.instructions = said, out.criteria = criteria, out.unit = unit;
  if (spoken) out.spoken = 0;   // its clip's place, set by plan
  if (type == "number" && q.contains("range")) {
    const double low = q["range"][0].get<double>(), high = q["range"][1].get<double>();
    const json step = q.contains("step") ? q["step"] : json(nullptr);
    const double ratio = step.is_number() ? (high - low) / step.get<double>() : 0;
    const bool divides = step.is_number() && step.get<double>() > 0 && isclose(ratio, std::nearbyint(ratio));
    if (!(low < high) || (!step.is_null() && !divides))
      throw refuse("an estimate's range runs low to high and its step, above 0, divides it: not [" +
                   number_text(q["range"][0]) + ", " + number_text(q["range"][1]) + "] in steps of " +
                   (step.is_null() ? std::string("None") : py_repr(step)));
    const size_t size = step.is_null() ? 128 : std::min<size_t>(128, size_t(std::nearbyint(ratio)) + 1);
    out.kind = Question::Estimate;
    const double at = (high - low) / double(size - 1);
    for (size_t i = 0; i + 1 < size; ++i) out.grid.push_back(low + double(i) * at);
    out.grid.push_back(high);
    out.criteria = q["range"];
    // the slot: the tokenizer's own numbers when every value is one token, else the grid's codes
    std::vector<std::vector<uint32_t>> numbers;
    for (double v : out.grid) {
      const double n = std::nearbyint(v);
      if (!numbers_ || std::abs(n - v) > std::max(1e-9 * std::max(std::abs(n), std::abs(v)), 1e-6)) break;
      const std::string s = number_text(json(int64_t(n)));
      const std::vector<uint32_t> g = single_ids({s, " " + s});
      if (g.empty() || tok_.encode(s, false).size() != 1) break;
      numbers.push_back(g);
    }
    if (numbers.size() == out.grid.size()) {
      out.groups = numbers;
      out.on_numbers = true;
    } else if (out.grid.size() <= 10) {
      for (size_t i = 0; i < out.grid.size(); ++i) out.groups.push_back(single_ids({std::to_string(i)}));
    } else {
      std::vector<std::string> keys;
      for (size_t i = 0; i < out.grid.size(); ++i) keys.push_back(std::to_string(i));
      for (const auto& [code, id] : aliases(keys)) {
        std::vector<uint32_t> g = {id};
        for (uint32_t x : single_ids({" " + code}))
          if (x != id) g.push_back(x);
        out.groups.push_back(g);
      }
    }
  } else if (type == "text" || type == "number" || type == "date") {
    out.kind = Question::Read;
  } else if (type == "noul") {
    out.kind = Question::Noul;
  } else if (type == "score") {
    out.kind = Question::Score;
    for (const auto& c : criteria) out.options.push_back(c.get<std::string>());
  } else {
    out.kind = multiple ? Question::Multiple : Question::Choice;
    for (const auto& [k, v] : criteria.items()) out.options.push_back(k);
    if (out.options.size() > kMaxOptions)
      throw refuse("a choice has at most " + std::to_string(kMaxOptions) + " options, not " +
                   std::to_string(out.options.size()));
  }
  if (out.kind == Question::Noul || out.kind == Question::Multiple) {
    const std::vector<uint32_t> yes = single_ids({"yes", "Yes", "YES"}), no = single_ids({"no", "No", "NO"});
    if (yes.empty() || no.empty()) throw std::runtime_error("d1: the tokenizer has no single-token yes / no");
    out.groups = {yes, no};
  } else if (out.kind == Question::Score) {
    for (size_t i = 0; i < out.options.size(); ++i) out.groups.push_back(single_ids({std::to_string(i)}));
  } else if (out.kind == Question::Choice) {
    for (const auto& [code, id] : aliases(out.options)) {
      std::vector<uint32_t> g = {id};
      for (uint32_t x : single_ids({" " + code}))
        if (x != id) g.push_back(x);
      out.groups.push_back(g);
    }
  }
  if (std::ranges::any_of(out.groups, [](const auto& g) { return g.empty(); }))
    throw refuse("an option has no single-token code");
  for (const auto& g : out.groups)
    for (uint32_t id : g)
      if (std::find(out.asked.begin(), out.asked.end(), id) == out.asked.end()) out.asked.push_back(id);
  if (out.kind == Question::Noul || out.kind == Question::Choice || out.kind == Question::Score)
    out.bucket = bucket_of(out.kind, out.kind == Question::Noul ? 2 : out.options.size());
  return out;
}

// prompt.question_block
std::wstring Decider::block(const Question& q) const {
  const std::string said = q.spoken ? narrow(std::wstring(1, kSpoken)) : py_str(q.instructions);
  const std::string unit = q.unit.is_null() ? "" : " " + py_str(q.unit);
  switch (q.kind) {
    case Question::Estimate: {
      const double low = q.grid.front(), high = q.grid.back(), step = (high - low) / double(q.grid.size() - 1);
      const std::string lo = fmt_g(low);
      if (q.on_numbers)
        return widen(said + "\n\nEstimate from " + lo + " to " + fmt_g(high) + unit + ", in steps of " + fmt_g(step) +
                     ". Reply with the number only.");
      std::vector<std::string> codes;
      if (q.grid.size() <= 10) {
        for (size_t i = 0; i < q.grid.size(); ++i) codes.push_back(std::to_string(i));
      } else {
        std::vector<std::string> keys;
        for (size_t i = 0; i < q.grid.size(); ++i) keys.push_back(std::to_string(i));
        for (const auto& [code, id] : aliases(keys)) codes.push_back(code);
      }
      return widen(said + "\n\nEstimate from " + lo + " to " + fmt_g(high) + unit + " on " +
                   std::to_string(q.grid.size()) + " equally spaced values, step " + fmt_g(step) + ": " +
                   codes.front() + " is " + lo + ", " + codes.back() + " is " + fmt_g(high) +
                   ". Reply with the code only.");
    }
    case Question::Read: {
      const std::string u = q.type == "number" && truthy(q.unit) ? " (unit: " + py_str(q.unit) + ")" : "";
      return widen(said + "\n\nRead the " + q.type + u + " from the state, or nothing if it is absent.");
    }
    case Question::Multiple: {
      std::string lines;
      for (const auto& [k, v] : q.criteria.items())
        lines += (lines.empty() ? "" : "\n") + json_string(k) + ": " + (truthy(v) ? py_str(v) : k);
      return widen(said + "\n\nOptions:\n" + lines + "\n\nReply with yes or no for each option.");
    }
    case Question::Choice: {
      std::string lines;
      const auto codes = aliases(q.options);
      size_t i = 0;
      for (const auto& [k, v] : q.criteria.items()) {
        std::string text = k;
        std::replace(text.begin(), text.end(), '_', ' ');
        lines += (lines.empty() ? "" : "\n") + codes[i++].first + " " + (truthy(v) ? py_str(v) : text);
      }
      return widen(said + "\n\nOptions:\n" + lines + "\n\nReply with the option code only.");
    }
    case Question::Noul: {
      std::string extra;
      if (truthy(q.criteria)) {
        const auto at = [&](const char* k) { return q.criteria.contains(k) ? py_str(q.criteria[k]) : "None"; };
        extra = "\nYes: " + at("true") + "\nNo: " + at("false");
      }
      return widen(said + extra + "\n\nReply with yes or no only.");
    }
    case Question::Score: {
      std::string legend;
      for (size_t i = 0; i < q.options.size(); ++i)
        legend += (i ? "\n" : "") + std::to_string(i) + " " + q.options[i];
      return widen(said + "\n\n" + legend + "\n\nReply with a single digit 0-" + std::to_string(q.options.size() - 1) +
                   " only.");
    }
  }
  return {};
}

// prompt.suffix_layout: the question and the assistant header up to its answer slot; each slot's token offset from the
// suffix's last token (one slot at 0, or a read's start: and end:, a multiple choice's "name": markers)
std::pair<std::wstring, std::vector<int>> Decider::suffix(const Question& q) const {
  std::wstring text = plain(block(q)) + widen(std::string(kImEnd) + "\n" + kImStart + "assistant\n" + kLead);
  std::vector<std::string> names;
  if (q.kind == Question::Read) names = {"start", "end"};
  if (q.kind == Question::Multiple)
    for (const auto& name : q.options) names.push_back(json_string(name));
  if (names.empty()) return {text, {0}};
  std::vector<size_t> ends;
  for (size_t i = 0; i < names.size(); ++i) {
    text += (i ? L"\n" : L"") + plain(widen(names[i])) + L":";
    ends.push_back(text.size());
  }
  std::vector<std::pair<uint32_t, uint32_t>> offsets;
  const std::vector<uint32_t> ids = tok_.encode_offsets(narrow(text), offsets);
  std::vector<int> slots;
  for (size_t chars : ends) {
    std::vector<std::pair<size_t, size_t>> hit;
    for (size_t i = 0; i < offsets.size(); ++i)
      if (offsets[i].first <= chars - 1 && chars - 1 < offsets[i].second) hit.emplace_back(i, offsets[i].second);
    if (hit.size() != 1) throw Refused("question '" + q.name + "': a slot marker has no colon token of its own");
    const auto [end, stop] = hit[0];
    if (!strip(text.substr(chars, stop - chars)).empty() || !rstrip(widen(tok_.decode({ids[end]}))).ends_with(L":"))
      throw Refused("question '" + q.name + "': a slot marker's token must end with its colon");
    slots.push_back(int(end) - int(ids.size()) + 1);
  }
  return {text, slots};
}

// ---------------------------------------------------------------------------------------------------------------- //
// audio

// One media item as a clip at 16 kHz (media.Reader._decoded: read, channels averaged, resampled) and its encoder rows
Plan::Clip Decider::clip(const json& item, const std::string& what) const {
  const auto refuse = [&](const std::string& why) { return Refused(what + ": " + why); };
  const std::string type = item.is_object() && item.contains("type") && item["type"].is_string()
                               ? item["type"].get<std::string>() : "";
  if (type == "image" || type == "image_url" || type == "video" || type == "video_url")
    throw refuse("pictures and video need the model's vision tower, which this server does not run: a media item "
                 "here is an audio clip");
  if (type != "audio" && type != "input_audio")
    throw refuse(R"(a media item is an audio clip: {"type": "input_audio", "input_audio": {"data": <base64>, )"
                 R"("format": "wav"}})");
  if (!audio_) throw refuse("audio needs the model's audio encoder, and this checkpoint has none (d1-Omni-2B has)");
  audio::Clip decoded;
  try {
    if (type == "input_audio") {
      const json& in = item.contains("input_audio") ? item["input_audio"] : json(nullptr);
      if (!in.is_object() || !in.contains("data") || !in["data"].is_string() || !in.contains("format") ||
          !in["format"].is_string())
        throw refuse(R"("input_audio" is {"data": <base64 of the file>, "format": "wav" | "mp3" | "flac"})");
      const std::string name = in["format"].get<std::string>();
      const std::optional<audio::Format> format = audio::format_named(name);
      if (!format) throw refuse("the format " + json(name).dump() + ": this server reads wav, mp3 and flac");
      decoded = audio::decode(audio::from_base64(in["data"].get<std::string>()), *format);
    } else {
      if (item.contains("path"))
        throw refuse(R"(this server reads no files: send the clip's bytes, {"type": "input_audio", "input_audio": )"
                     R"({"data": <base64>, "format": "wav"}})");
      const json& wave = item.contains("audio") ? item["audio"] : json(nullptr);
      const json& rate = item.contains("sampling_rate") ? item["sampling_rate"] : json(nullptr);
      if (!rate.is_number_integer() || rate.get<int64_t>() <= 0 || rate.get<int64_t>() > int64_t(audio::kMaxRate))
        throw refuse("a waveform needs its sampling_rate (a whole number of Hz)");
      if (!wave.is_array() || wave.empty())
        throw refuse(R"("audio" is the waveform: [samples], or [[channel samples], ...])");
      const auto number = [&](const json& v) {
        if (!v.is_number()) throw refuse("a waveform holds numbers only");
        return v.get<float>();   // np.asarray(wave, dtype=np.float32)
      };
      decoded.rate = uint32_t(rate.get<int64_t>());
      if (!wave[0].is_array()) {
        decoded.channels = 1;
        for (const json& v : wave) decoded.samples.push_back(number(v));
      } else {   // (channels, samples) or (samples, channels): a clip never has more channels than samples
        const size_t rows = wave.size(), cols = wave[0].size();
        for (const json& r : wave)
          if (!r.is_array() || r.size() != cols) throw refuse("a waveform's rows hold the same count of samples");
        const bool by_channel = rows <= cols;
        decoded.channels = uint32_t(by_channel ? rows : cols);
        if (decoded.channels > audio::kMaxChannels || cols == 0) audio::check(decoded);   // refused before a copy
        decoded.samples.resize(rows * cols);
        for (size_t r = 0; r < rows; ++r)
          for (size_t c = 0; c < cols; ++c)
            decoded.samples[by_channel ? c * rows + r : r * cols + c] = number(wave[r][c]);
      }
      audio::check(decoded);
    }
    Plan::Clip out;
    out.samples = audio::to_16k(decoded);
    out.rows = uint32_t(audio::tokens(out.samples.size()));
    return out;
  } catch (const audio::Refused& e) {
    throw refuse(e.what());
  }
}

// One clip's markup as the processor expands it (media.Reader._encode): the span pair around its <|audio|> run
std::wstring Decider::markup(const Plan::Clip& clip) const {
  std::wstring run;
  for (uint32_t i = 0; i < clip.rows; ++i) run += L"<|audio|>";
  return L"<|vision_start|>" + run + L"<|vision_end|>";
}

// ---------------------------------------------------------------------------------------------------------------- //
// a request

Plan Decider::plan(const json& request) const {
  if (!request.is_object()) throw Refused(R"(a request is an object: {"state": ..., "questions": {...}})");
  if (!request.contains("state")) throw Refused(R"("state" is required: a string, any JSON value, or null)");
  Plan plan;
  uint32_t set_size = set_size_;
  if (request.contains("read_kwargs") && !request["read_kwargs"].is_null()) {
    const json& kw = request["read_kwargs"];
    if (!kw.is_object()) throw Refused(R"("read_kwargs" is an object)");
    for (const auto& [k, v] : kw.items()) {
      if (k == "set_size") {
        if (!v.is_number_integer() || v.get<int64_t>() < 1)
          throw Refused("set_size must be a whole number from 1, not " + v.dump());
        set_size = std::saturating_cast<uint32_t>(v.get<int64_t>());
      } else if (k == "score_readout") {
        if (!v.is_string() || !std::set<std::string>{"mean", "median", "argmax"}.contains(v.get<std::string>()))
          throw Refused("score_readout " + v.dump() + ": one of mean, median, argmax");
        plan.score_readout = v.get<std::string>();
      } else if (k == "abstain_below") {
        if (v.is_null()) continue;
        if (!v.is_number() || !(v.get<double>() > 0 && v.get<double>() <= 1))
          throw Refused("abstain_below " + v.dump() + ": a share in (0, 1]");
        plan.abstain_below = v.get<double>();
      } else {
        throw Refused("read_kwargs '" + k + "': this server reads set_size, score_readout and abstain_below");
      }
    }
  }
  const json& questions = request.contains("questions") ? request["questions"] : json(nullptr);
  if (!questions.is_object())
    throw Refused(R"("questions" is an object of name to question: {"refund": {"type": "noul", "instructions": )"
                  R"("Is it a refund request?"}})");
  if (questions.size() > kMaxQuestions)
    throw Refused("a request asks at most " + std::to_string(kMaxQuestions) + " questions, not " +
                  std::to_string(questions.size()));
  for (const auto& [name, q] : questions.items()) plan.questions.push_back(question(name, q));

  // the clips: the request's media, then each spoken question's (d1's order: they head the state, then sit in their
  // questions' blocks)
  const json& media = request.contains("media") ? request["media"] : json(nullptr);
  if (!media.is_null() && !media.is_array())
    throw Refused(R"("media" is a list of audio clips: [{"type": "input_audio", "input_audio": {"data": <base64>, )"
                  R"("format": "wav"}}])");
  double seconds = 0;
  const auto add = [&](const json& item, const std::string& what) {
    plan.clips.push_back(clip(item, what));
    seconds += double(plan.clips.back().samples.size()) / audio::kTargetRate;
    if (seconds > kMaxRequestAudioSeconds)
      throw Refused(what + ": past the " + std::to_string(int(kMaxRequestAudioSeconds)) +
                    " s of audio one request holds");
  };
  if (media.is_array())
    for (size_t i = 0; i < media.size(); ++i) add(media[i], "media item " + std::to_string(i));
  const size_t state_clips = plan.clips.size();
  for (Question& q : plan.questions)
    if (q.spoken) {
      q.spoken = uint32_t(plan.clips.size());
      add(q.instructions, "question '" + q.name + "' (spoken)");
    }
  std::wstring heads;
  for (size_t c = 0; c < state_clips; ++c) heads += markup(plan.clips[c]);

  const json& state = request["state"];
  const bool has_state = !state.is_null();
  const std::wstring block = state_block(state);
  plan.context = block.substr(0, block.size() - 2);
  if (has_state && !state.is_string()) {
    Paths p{plan.context, {}};
    p.value(0, "");
    plan.paths = std::move(p.out);
  }
  std::vector<size_t> boundaries;
  const std::wstring escaped = has_state ? plain(block, &boundaries) : L"";
  const std::wstring header = has_state ? widen(kQuestionHeader) : L"";
  const std::wstring prefix =
      widen(bos_ + kImStart + "user\n") + heads + (has_state ? escaped + L"\n" + header : L"");
  std::vector<std::pair<std::wstring, std::vector<int>>> suffixes;
  for (const Question& q : plan.questions) {
    suffixes.push_back(suffix(q));
    if (q.spoken) {   // Reader.place: the clip's markup where its text would be; the slots' offsets stand
      std::wstring& text = suffixes.back().first;
      const size_t at = text.find(kSpoken);
      if (at == std::wstring::npos || text.find(kSpoken, at + 1) != std::wstring::npos)
        throw std::runtime_error("d1: a spoken question's block holds its place once");
      text.replace(at, 1, markup(plan.clips[*q.spoken]));
    }
  }

  for (size_t k = 0; k < plan.questions.size(); k += set_size) {
    const size_t end = std::min(plan.questions.size(), k + set_size);
    const bool reads = std::any_of(plan.questions.begin() + long(k), plan.questions.begin() + long(end),
                                   [](const Question& q) { return q.kind == Question::Read; });
    const std::wstring text = prefix + suffixes[k].first;
    std::vector<std::pair<uint32_t, uint32_t>> offsets;
    Sequence seq;
    seq.ids = reads ? tok_.encode_offsets(narrow(text), offsets) : tok_.encode(narrow(text), false);
    const size_t own = tok_.encode(narrow(suffixes[k].first), false).size();
    if (own > seq.ids.size()) throw std::runtime_error("d1: a question's tokens past its prompt's");
    seq.state_len = uint32_t(seq.ids.size() - own);
    seq.question.assign(seq.state_len, -1);
    seq.question.resize(seq.ids.size(), 1);
    Plan::Group group;
    const auto slots = [&](size_t qi, size_t length) {
      const auto& rel = suffixes[qi].second;
      for (size_t s = 0; s < rel.size(); ++s) {
        if (!(-int(length) < rel[s] && rel[s] <= 0) || (s > 0 && rel[s] <= rel[s - 1]) || rel.back() != 0)
          throw std::runtime_error("d1: slots must be increasing positions inside their question");
        group.slots.push_back({uint32_t(qi), uint32_t(s), uint32_t(int(seq.ids.size()) - 1 + rel[s]),
                               plan.questions[qi].kind == Question::Read});
      }
    };
    slots(k, seq.ids.size() - seq.state_len);
    for (size_t qi = k + 1; qi < end; ++qi) {
      const std::vector<uint32_t> ids = tok_.encode(narrow(header + suffixes[qi].first), false);
      seq.ids.insert(seq.ids.end(), ids.begin(), ids.end());
      seq.question.resize(seq.ids.size(), int32_t(qi - k + 1));
      slots(qi, ids.size());
    }
    if (seq.ids.size() > kPassRows)
      throw Refused("a sequence of " + std::to_string(seq.ids.size()) + " tokens (the state and up to " +
                    std::to_string(set_size) + " questions) is past the pass's " + std::to_string(kPassRows) +
                    " rows: a shorter state or a smaller read_kwargs.set_size");
    if (reads) {   // pointer.state_positions: each prompt token's span of the state text, none outside it
      const size_t start = has_state ? prefix.size() - (escaped.size() + 1 + header.size()) : prefix.size();
      const size_t len = plan.context.size();
      const size_t stop = start + size_t(std::upper_bound(boundaries.begin(), boundaries.end(), len) -
                                         boundaries.begin()) - 1;
      const auto blank = [&](size_t a, size_t b) {
        return a >= b || strip(std::wstring_view(text).substr(a, b - a)).empty();
      };
      for (const auto& [a, b] : offsets) {
        std::optional<std::pair<uint32_t, uint32_t>> span;
        const size_t lo = std::max<size_t>(a, start), hi = std::min<size_t>(b, has_state ? stop : start);
        if (has_state && lo < hi && blank(a, lo) && blank(hi, b)) {
          const size_t left = boundaries[lo - start], right = boundaries[hi - start];
          const std::wstring_view piece = std::wstring_view(plan.context).substr(left, right - left);
          if (left < right && right <= len && !strip(piece).empty())
            span = std::pair<uint32_t, uint32_t>(uint32_t(left), uint32_t(right));
        }
        group.offsets.push_back(span);
      }
      if (group.offsets.empty() || group.offsets[0])
        throw std::runtime_error("d1: position 0 must be a template token for the nothing readout");
      for (size_t i = 0; i < group.offsets.size(); ++i)
        if (group.offsets[i]) group.width = uint32_t(i + 1);
      group.width = std::max(group.width, 1u);
      seq.state_rows = group.width;
    }
    if (!plan.clips.empty()) {   // each <|audio|> run's clip: the state's, then the packed questions' spoken ones
      std::vector<uint32_t> order;
      for (size_t c = 0; c < state_clips; ++c) order.push_back(uint32_t(c));
      for (size_t qi = k; qi < end; ++qi)
        if (plan.questions[qi].spoken) order.push_back(*plan.questions[qi].spoken);
      for (size_t i = 0; i < seq.ids.size(); ++i)
        if (seq.ids[i] == audio_id_ && (i == 0 || seq.ids[i - 1] != audio_id_)) {
          if (group.runs.size() == order.size()) throw std::runtime_error("d1: more <|audio|> runs than clips");
          const uint32_t c = order[group.runs.size()];
          if (i + plan.clips[c].rows > seq.ids.size() ||
              std::any_of(seq.ids.begin() + long(i), seq.ids.begin() + long(i + plan.clips[c].rows),
                          [&](uint32_t id) { return id != audio_id_; }) ||
              (i + plan.clips[c].rows < seq.ids.size() && seq.ids[i + plan.clips[c].rows] == audio_id_))
            throw std::runtime_error("d1: an <|audio|> run is not its clip's length");
          group.runs.push_back({c, uint32_t(i)});
        }
      if (group.runs.size() != order.size()) throw std::runtime_error("d1: fewer <|audio|> runs than clips");
    }
    for (const Plan::Slot& s : group.slots) {
      if (s.read) {
        seq.slot_rows.push_back(s.row);
      } else {
        seq.head_rows.push_back(s.row);
        seq.head_ids.push_back(plan.questions[s.question].asked);
      }
    }
    plan.input_tokens += uint32_t(seq.ids.size());
    plan.sequences.push_back(std::move(seq));
    plan.groups.push_back(std::move(group));
  }
  return plan;
}

// ---------------------------------------------------------------------------------------------------------------- //
// the answers

json Decider::answer(const Plan& plan, const std::vector<Answer>& passes, uint32_t hidden) const {
  if (passes.size() != plan.sequences.size()) throw std::runtime_error("d1: one pass a sequence");
  std::vector<std::map<uint32_t, std::vector<double>>> codes(plan.questions.size());   // slot -> probabilities
  std::vector<json> reads(plan.questions.size());
  const auto readout = [&](const Question& q, const std::vector<double>& asked) {   // prompt.readout
    std::vector<double> scores;
    for (const auto& g : q.groups) {
      double best = -std::numeric_limits<double>::infinity();
      for (uint32_t id : g)
        best = std::max(best, asked[size_t(std::find(q.asked.begin(), q.asked.end(), id) - q.asked.begin())]);
      scores.push_back(best);
    }
    if (!q.bucket.empty()) {
      const auto t = temperatures_.find(q.bucket);
      const double temp = t == temperatures_.end() ? temperature_ : t->second;
      if (temp != 1.0)
        for (double& s : scores) s /= temp;
    }
    return softmax(scores);
  };
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const Plan::Group& g = plan.groups[gi];
    const Answer& a = passes[gi];
    size_t at = 0, read = 0;
    std::map<uint32_t, std::array<const uint16_t*, 2>> queries;
    for (const Plan::Slot& s : g.slots) {
      const Question& q = plan.questions[s.question];
      if (s.read) {
        queries[s.question][s.index] = a.slot_hidden.data() + size_t(read++) * hidden;
        continue;
      }
      std::vector<double> asked;
      for (size_t i = 0; i < q.asked.size(); ++i) asked.push_back(bf16_value(a.logits.at(at + i)));
      at += q.asked.size();
      codes[s.question][s.index] = readout(q, asked);
    }
    // pointer.read_logits and pointer.spans: the start and end queries against the state rows, row 0 for nothing
    const size_t width = g.width;
    for (const auto& [qi, rows] : queries) {
      const Question& q = plan.questions[qi];
      std::array<std::vector<double>, 2> logp;
      for (int e = 0; e < 2; ++e) {
        std::vector<double>& l = logp[size_t(e)];
        l.assign(width, -std::numeric_limits<double>::infinity());
        for (size_t t = 0; t < width; ++t) {
          if (t != 0 && !g.offsets[t]) continue;
          double dot = 0;
          for (uint32_t d = 0; d < hidden; ++d)
            dot += bf16_value(rows[size_t(e)][d]) * bf16_value(a.state_hidden[t * hidden + d]);
          l[t] = dot / std::sqrt(double(hidden));
        }
        const double m = *std::max_element(l.begin(), l.end());
        double z = 0;
        for (double v : l) z += std::exp(v - m);
        for (double& v : l) v -= m + std::log(z);
      }
      const double found = -std::expm1(logp[0][0]);
      const size_t cap_tokens = q.type == "text" ? 512 : 32;
      size_t first = 0, last = 0;
      if (width > 1 && found >= 0.5) {
        const size_t cap = std::min(cap_tokens, width - 1);
        double best = -std::numeric_limits<double>::infinity();
        bool any = false;
        for (size_t s = 1; s < width; ++s) {
          double wmax = -std::numeric_limits<double>::infinity();
          size_t widx = s;
          for (size_t e = s; e < std::min(width, s + cap); ++e)
            if (logp[1][e] > wmax) wmax = logp[1][e], widx = e;
          const double score = logp[0][s] + wmax;
          if (!any || score > best) best = score, first = s, last = widx, any = true;
        }
      }
      json r = json::object();
      if (first == 0 && last == 0) {
        r = {{"text", nullptr}, {"span", nullptr}};
      } else {   // StatePositions.read
        if (!(first <= last && last < g.offsets.size() && last - first < cap_tokens))
          throw std::runtime_error("d1: invalid pointer endpoints");
        if (!g.offsets[first] || !g.offsets[last]) throw std::runtime_error("d1: the pointer leaves the state text");
        size_t a0 = g.offsets[first]->first, b0 = g.offsets[last]->second;
        while (a0 < b0 && is_space(plan.context[a0])) ++a0;
        while (b0 > a0 && is_space(plan.context[b0 - 1])) --b0;
        std::vector<const std::tuple<size_t, size_t, std::string>*> held;
        for (const auto& p : plan.paths)
          if (std::get<0>(p) < b0 && a0 < std::get<1>(p)) held.push_back(&p);
        if (held.size() == 1) {
          const auto& [ps, pe, path] = *held[0];
          a0 = std::max(a0, ps), b0 = std::min(b0, pe);
          r = {{"text", json_text(plan.context.substr(a0, b0 - a0))}, {"span", {a0, b0}}, {"path", path}};
        } else {
          r = {{"text", narrow(plan.context.substr(a0, b0 - a0))}, {"span", {a0, b0}}};
        }
      }
      r["found"] = found;
      reads[qi] = r;
    }
  }

  json answers = json::object();
  for (size_t qi = 0; qi < plan.questions.size(); ++qi) {
    const Question& q = plan.questions[qi];
    json out;
    switch (q.kind) {
      case Question::Noul:
        out = {{"type", "noul"}, {"noul", codes[qi][0][0]}};
        break;
      case Question::Multiple: {
        json chosen = json::array(), probs = json::object();
        for (size_t i = 0; i < q.options.size(); ++i) {
          const double p = through("multiple", codes[qi][uint32_t(i)][0]);
          if (p >= 0.5) chosen.push_back(q.options[i]);
          probs[q.options[i]] = p;
        }
        out = {{"type", "choice"}, {"choices", chosen}, {"probabilities", probs}};
        break;
      }
      case Question::Choice: {
        const std::vector<double>& p = codes[qi][0];
        size_t pick = argmax(p);
        if (plan.abstain_below) {   // api.abstain_option and choice_index
          std::optional<size_t> idk;
          size_t i = 0;
          for (const auto& [k, v] : q.criteria.items()) {
            std::wstring t = strip(widen(truthy(v) ? py_str(v) : k));
            for (wchar_t& c : t) c = c >= L'A' && c <= L'Z' ? c + 32 : c == 0x2019 ? L'\'' : c;
            while (!t.empty() && (t.back() == L'.' || t.back() == L'!')) t.pop_back();
            if (!idk && (t == L"i don't know" || t == L"i do not know" || t == L"i don't know the answer" ||
                         t == L"i do not know the answer"))
              idk = i;
            ++i;
          }
          if (idk) {
            double total = 0, most = -1;
            for (size_t j = 0; j < p.size(); ++j)
              if (j != *idk) total += p[j], most = std::max(most, p[j]);
            if (total <= 0 || most < *plan.abstain_below * total) pick = *idk;
          }
        }
        json probs = json::object();
        for (size_t i = 0; i < q.options.size(); ++i) probs[q.options[i]] = p[i];
        out = {{"type", "choice"}, {"choice", q.options[pick]}, {"confidence", p[pick]}, {"probabilities", probs}};
        break;
      }
      case Question::Score: {
        const std::vector<double>& p = codes[qi][0];
        const size_t best = argmax(p);
        double level = 0;
        if (plan.score_readout == "mean") {
          for (size_t i = 0; i < p.size(); ++i) level += double(i) * p[i];
        } else if (plan.score_readout == "argmax") {
          level = double(best);
        } else {   // the median: the first level whose cumulative probability reaches one half
          double total = 0, mass = 0;
          for (double x : p) total += x;
          if (total == 0) total = 1;
          level = double(p.size() - 1);
          for (size_t i = 0; i < p.size(); ++i)
            if ((mass += p[i] / total) >= 0.5) {
              level = double(i);
              break;
            }
        }
        json probs = json::object(), legend = json::object();
        for (size_t i = 0; i < p.size(); ++i) probs[std::to_string(i)] = p[i], legend[std::to_string(i)] = q.options[i];
        out = {{"type", "score"}, {"score", level}, {"confidence", p[best]}, {"probabilities", probs},
               {"legend", legend}};
        break;
      }
      case Question::Estimate: {   // grid.read: the median and the central 80 % at the calibration's levels
        const std::vector<double>& p = codes[qi][0];
        const double total = fsum(p);
        const auto level = [&](double share) {   // calibration.level: the estimate table read backwards
          const auto it = tables_.find("estimate");
          if (it == tables_.end() || it->second.empty()) return share;
          const auto& k = it->second;
          const size_t i = size_t(std::lower_bound(k.begin(), k.end(), share,
                                                   [](const auto& e, double v) { return e.second < v; }) - k.begin());
          if (i == 0) return k[0].first;
          if (i == k.size()) return k.back().first;
          return k[i - 1].first +
                 (share - k[i - 1].second) * (k[i].first - k[i - 1].first) / (k[i].second - k[i - 1].second);
        };
        const std::array<double, 3> at = {level(0.1), level(0.5), level(0.9)};
        std::array<std::optional<double>, 3> got;
        double mass = 0;
        for (size_t i = 0; i < p.size(); ++i) {
          mass += p[i] / total;
          for (size_t j = 0; j < 3; ++j)
            if (!got[j] && mass >= at[j]) got[j] = q.grid[i];
        }
        for (auto& v : got)
          if (!v) v = q.grid.back();
        out = {{"type", "number"}, {"number", *got[1]}, {"interval", {*got[0], *got[2]}}, {"unit", q.unit}};
        break;
      }
      case Question::Read: {   // api.answer: the found probability through its table, the value parsed in its state
        const json& r = reads[qi];
        const double found = through("found:" + q.type, r["found"].get<double>());
        const bool present = found >= 0.5;
        const json text = present ? r["text"] : json(nullptr), span = present ? r["span"] : json(nullptr);
        json value = text, unit = q.unit;
        if (!text.is_null() && q.type == "number") {
          const std::wstring t = widen(text.get<std::string>());
          if (!truthy(unit)) {
            const auto w = written_unit(t);
            unit = w ? json(narrow(*w)) : json(nullptr);
          }
          value = parse_number(t, plan.context,
                               q.unit.is_string() ? std::optional<std::wstring>(widen(q.unit.get<std::string>()))
                                                  : std::nullopt);
        } else if (!text.is_null() && q.type == "date") {
          const auto d = parse_date(widen(text.get<std::string>()), plan.context).first;
          value = d ? json(*d) : json(nullptr);
        }
        out = {{"type", q.type}, {q.type, value}, {"span", span}, {"found", found}};
        if (q.type != "text") out["text"] = text;
        if (present && r.contains("path")) out["path"] = r["path"];
        if (q.type == "number") out["unit"] = unit;
        break;
      }
    }
    answers[q.name] = out;
  }
  return {{"answers", answers}, {"usage", {{"input_tokens", plan.input_tokens}, {"output_tokens", 0}}}};
}

}  // namespace runtime::lfm3
