#include "server/structured_output.h"

#include <algorithm>
#include <map>
#include <set>

namespace server {
namespace {

using ojson = nlohmann::ordered_json;
using grammar::ByteSet;
using grammar::Elem;
using grammar::Grammar;

constexpr uint32_t kInf = UINT32_MAX;
// The longest bounded repetition built out (minLength, maxItems, ...): a larger bound in a strict schema is refused, in
// one that is not strict it is read as no bound.
constexpr uint32_t kMaxBound = 10000;

// Keywords that constrain a value which the grammar does not enforce.
const std::set<std::string> kUnsupported = {
    "pattern", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "patternProperties", "propertyNames", "minProperties", "maxProperties", "uniqueItems", "contains", "minContains",
    "maxContains", "not", "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies",
    "unevaluatedProperties", "unevaluatedItems", "contentEncoding", "contentMediaType", "contentSchema", "oneOf",
    "$dynamicRef", "$recursiveRef"};

ByteSet range(unsigned lo, unsigned hi) {
  ByteSet s;
  for (unsigned b = lo; b <= hi; ++b) s.set(b);
  return s;
}

// The JSON pieces and the schema compiler over one grammar.
class Compiler {
 public:
  Compiler(Grammar& g, const ojson& root, bool strict, std::string where)
      : g_(g), root_(root), strict_(strict), where_(std::move(where)) {}

  uint32_t value(const ojson& s, const std::string& at);
  uint32_t any_value();
  uint32_t any_object();
  // `item` min..max times (max kInf: no bound), each after the first preceded by `sep`
  uint32_t repeat(const std::vector<Elem>& item, uint32_t min, uint32_t max, const std::vector<Elem>& sep);
  uint32_t ws();
  uint32_t ws_bounded(uint32_t n);   // [ \t\n\r]{0,n}
  uint32_t literal_alts(const std::vector<std::string>& texts);
  // Bytes up to and including `stop` (which they never hold before it).
  uint32_t until(const std::string& stop);
  [[noreturn]] void refuse(const std::string& at, const std::string& what) const {
    throw SchemaError(where_ + (at.empty() ? "" : at) + ": " + what);
  }
  bool strict() const { return strict_; }
  // A strict schema's keyword the grammar does not enforce: refused; read past otherwise.
  void unsupported(const std::string& at, const std::string& keyword) const {
    if (strict_)
      refuse(at, "\"" + keyword + "\" is not enforced by structured output (a strict schema may use type, properties, "
                 "required, additionalProperties, items, prefixItems, minItems, maxItems, minLength, maxLength, enum, "
                 "const, anyOf, $ref and $defs)");
  }
  // minLength / minItems (`upper` false, default 0) and maxLength / maxItems (`upper`, default no bound)
  uint32_t bound(const ojson& s, const char* key, bool upper, const std::string& at) const {
    const auto it = s.find(key);
    if (it == s.end()) return upper ? kInf : 0;
    if (!it->is_number_integer() || it->get<int64_t>() < 0) refuse(at, std::string("\"") + key + "\" must be a non-negative integer");
    const int64_t v = it->get<int64_t>();
    if (v > kMaxBound) {
      if (strict_) refuse(at, std::string("\"") + key + "\" above " + std::to_string(kMaxBound) + " is not enforced");
      return upper ? kInf : kMaxBound;
    }
    return static_cast<uint32_t>(v);
  }

 private:
  uint32_t string_rule(uint32_t min, uint32_t max);
  uint32_t chr();
  uint32_t number();
  uint32_t integer();
  uint32_t object(const ojson& s, const std::string& at);
  uint32_t array(const ojson& s, const std::string& at);
  uint32_t typed(const std::string& type, const ojson& s, const std::string& at);
  uint32_t ref(const std::string& ref, const std::string& at);
  uint32_t opt_chain(const std::vector<Elem>& later, uint32_t count);

  Grammar& g_;
  const ojson& root_;
  bool strict_;
  std::string where_;
  uint32_t ws_ = Grammar::kNoRule, chr_ = Grammar::kNoRule, string_ = Grammar::kNoRule, number_ = Grammar::kNoRule,
           integer_ = Grammar::kNoRule, any_ = Grammar::kNoRule, any_object_ = Grammar::kNoRule;
  std::map<std::string, uint32_t> refs_;
  std::map<uint32_t, uint32_t> ws_n_;
};

uint32_t Compiler::ws() {
  if (ws_ != Grammar::kNoRule) return ws_;
  // "", a space, or a newline and up to 40 spaces or tabs of indent (llama.cpp's bounded space rule)
  const uint32_t indent = repeat({g_.bytes(ByteSet().set(' ').set('\t'))}, 0, 40, {});
  ws_ = g_.add_rule();
  g_.alt(ws_, {});
  g_.alt(ws_, {g_.byte(' ')});
  g_.alt(ws_, {g_.byte('\n'), Grammar::ref(indent)});
  return ws_;
}

uint32_t Compiler::ws_bounded(uint32_t n) {
  if (const auto it = ws_n_.find(n); it != ws_n_.end()) return it->second;
  ByteSet s;
  s.set(' ').set('\t').set('\n').set('\r');
  const uint32_t r = repeat({g_.bytes(s)}, 0, n, {});
  ws_n_[n] = r;
  return r;
}

uint32_t Compiler::opt_chain(const std::vector<Elem>& later, uint32_t count) {
  if (count == kInf) {   // later*
    const uint32_t star = g_.add_rule();
    std::vector<Elem> loop = later;
    loop.push_back(Grammar::ref(star));
    g_.alt(star, loop);
    g_.alt(star, {});
    return star;
  }
  uint32_t prev = g_.seq({});   // nothing more
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t r = g_.add_rule();
    std::vector<Elem> one = later;
    one.push_back(Grammar::ref(prev));
    g_.alt(r, one);
    g_.alt(r, {});
    prev = r;
  }
  return prev;
}

uint32_t Compiler::repeat(const std::vector<Elem>& item, uint32_t min, uint32_t max, const std::vector<Elem>& sep) {
  if (max == 0) return g_.seq({});
  std::vector<Elem> later = sep;
  later.insert(later.end(), item.begin(), item.end());
  const uint32_t rest = opt_chain(later, max == kInf ? kInf : max - std::max<uint32_t>(min, 1));
  std::vector<Elem> first = item;
  for (uint32_t i = 1; i < min; ++i) first.insert(first.end(), later.begin(), later.end());
  first.push_back(Grammar::ref(rest));
  const uint32_t r = g_.add_rule();
  g_.alt(r, first);
  if (min == 0) g_.alt(r, {});
  return r;
}

uint32_t Compiler::chr() {
  if (chr_ != Grammar::kNoRule) return chr_;
  ByteSet plain = range(0x20, 0x7F);
  plain.reset('"').reset('\\');
  const Elem hex = g_.bytes(range('0', '9') | range('a', 'f') | range('A', 'F'));
  const Elem cont = g_.bytes(range(0x80, 0xBF));
  ByteSet esc;
  for (const char c : std::string("\"\\/bfnrt")) esc.set(static_cast<unsigned char>(c));
  chr_ = g_.add_rule();
  g_.alt(chr_, {g_.bytes(plain)});
  g_.alt(chr_, {g_.byte('\\'), g_.bytes(esc)});
  g_.alt(chr_, {g_.byte('\\'), g_.byte('u'), hex, hex, hex, hex});
  // one UTF-8 character of 2, 3 or 4 bytes (a character counts once for minLength / maxLength)
  g_.alt(chr_, {g_.bytes(range(0xC2, 0xDF)), cont});
  g_.alt(chr_, {g_.bytes(range(0xE0, 0xEF)), cont, cont});
  g_.alt(chr_, {g_.bytes(range(0xF0, 0xF4)), cont, cont, cont});
  return chr_;
}

uint32_t Compiler::string_rule(uint32_t min, uint32_t max) {
  if (min == 0 && max == kInf && string_ != Grammar::kNoRule) return string_;
  const uint32_t chars = repeat({Grammar::ref(chr())}, min, max, {});
  const uint32_t r = g_.seq({g_.byte('"'), Grammar::ref(chars), g_.byte('"')});
  if (min == 0 && max == kInf) string_ = r;
  return r;
}

uint32_t Compiler::integer() {
  if (integer_ != Grammar::kNoRule) return integer_;
  const uint32_t digits = repeat({g_.bytes(range('0', '9'))}, 0, 19, {});
  const uint32_t body = g_.add_rule();
  g_.alt(body, {g_.byte('0')});
  g_.alt(body, {g_.bytes(range('1', '9')), Grammar::ref(digits)});
  integer_ = g_.add_rule();
  g_.alt(integer_, {Grammar::ref(body)});
  g_.alt(integer_, {g_.byte('-'), Grammar::ref(body)});
  return integer_;
}

uint32_t Compiler::number() {
  if (number_ != Grammar::kNoRule) return number_;
  const uint32_t frac_digits = repeat({g_.bytes(range('0', '9'))}, 1, 20, {});
  const uint32_t frac = g_.add_rule();
  g_.alt(frac, {});
  g_.alt(frac, {g_.byte('.'), Grammar::ref(frac_digits)});
  const uint32_t exp_digits = repeat({g_.bytes(range('0', '9'))}, 1, 3, {});
  const uint32_t sign = g_.add_rule();
  g_.alt(sign, {});
  g_.alt(sign, {g_.bytes(ByteSet().set('+').set('-'))});
  const uint32_t exp = g_.add_rule();
  g_.alt(exp, {});
  g_.alt(exp, {g_.bytes(ByteSet().set('e').set('E')), Grammar::ref(sign), Grammar::ref(exp_digits)});
  number_ = g_.seq({Grammar::ref(integer()), Grammar::ref(frac), Grammar::ref(exp)});
  return number_;
}

uint32_t Compiler::literal_alts(const std::vector<std::string>& texts) {
  const uint32_t r = g_.add_rule();
  for (const std::string& t : texts) g_.alt(r, g_.lit(t));
  return r;
}

uint32_t Compiler::until(const std::string& stop) {
  // KMP over `stop`: rule k = `k` of its bytes matched; the stop's distinct bytes step on, any other byte back to 0
  const size_t m = stop.size();
  std::vector<size_t> fail(m + 1, 0);
  for (size_t i = 1, k = 0; i < m; ++i) {
    while (k > 0 && stop[i] != stop[k]) k = fail[k];
    if (stop[i] == stop[k]) ++k;
    fail[i + 1] = k;
  }
  const auto delta = [&](size_t k, char c) {
    while (k > 0 && (k == m || stop[k] != c)) k = fail[k];
    return stop[k] == c ? k + 1 : 0;
  };
  ByteSet in_stop;
  for (const char c : stop) in_stop.set(static_cast<unsigned char>(c));
  std::vector<uint32_t> rules(m);
  for (size_t k = 0; k < m; ++k) rules[k] = g_.add_rule();
  for (size_t k = 0; k < m; ++k) {
    g_.alt(rules[k], {g_.bytes(~in_stop), Grammar::ref(rules[0])});
    for (size_t b = 0; b < 256; ++b) {
      if (!in_stop.test(b)) continue;
      const size_t next = delta(k, static_cast<char>(b));
      if (next == m) g_.alt(rules[k], {g_.byte(static_cast<unsigned char>(b))});
      else g_.alt(rules[k], {g_.byte(static_cast<unsigned char>(b)), Grammar::ref(rules[next])});
    }
  }
  return rules[0];
}

uint32_t Compiler::any_value() {
  if (any_ != Grammar::kNoRule) return any_;
  any_ = g_.add_rule();
  const uint32_t arr = g_.add_rule();
  const uint32_t items = repeat({Grammar::ref(any_)}, 0, kInf, {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())});
  g_.alt(arr, {g_.byte('['), Grammar::ref(ws()), Grammar::ref(items), Grammar::ref(ws()), g_.byte(']')});
  g_.alt(any_, {Grammar::ref(any_object())});
  g_.alt(any_, {Grammar::ref(arr)});
  g_.alt(any_, {Grammar::ref(string_rule(0, kInf))});
  g_.alt(any_, {Grammar::ref(number())});
  g_.alt(any_, g_.lit("true"));
  g_.alt(any_, g_.lit("false"));
  g_.alt(any_, g_.lit("null"));
  return any_;
}

uint32_t Compiler::any_object() {
  if (any_object_ != Grammar::kNoRule) return any_object_;
  any_object_ = g_.add_rule();
  const uint32_t member = g_.seq({Grammar::ref(string_rule(0, kInf)), Grammar::ref(ws()), g_.byte(':'),
                                  Grammar::ref(ws()), Grammar::ref(any_value())});
  const uint32_t members =
      repeat({Grammar::ref(member)}, 0, kInf, {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())});
  g_.alt(any_object_, {g_.byte('{'), Grammar::ref(ws()), Grammar::ref(members), Grammar::ref(ws()), g_.byte('}')});
  return any_object_;
}

uint32_t Compiler::ref(const std::string& r, const std::string& at) {
  if (const auto it = refs_.find(r); it != refs_.end()) return it->second;
  if (r.empty() || r[0] != '#') refuse(at, "\"$ref\" " + r + " is not a pointer into the schema");
  const ojson* target = nullptr;
  try {
    target = &root_.at(nlohmann::ordered_json::json_pointer(r.substr(1)));
  } catch (const std::exception&) {
    refuse(at, "\"$ref\" " + r + " points at nothing in the schema");
  }
  // the rule is named before it is built: a schema that refers to itself refers to this rule
  const uint32_t rule = g_.add_rule();
  refs_[r] = rule;
  g_.alt(rule, {Grammar::ref(value(*target, r.substr(1)))});
  return rule;
}

uint32_t Compiler::value(const ojson& s, const std::string& at) {
  if (s.is_boolean()) {
    if (!s.get<bool>()) {
      if (strict_) refuse(at, "the schema false allows no value");
    }
    return any_value();
  }
  if (!s.is_object()) refuse(at, "a schema must be an object or a boolean");
  for (const auto& [key, v] : s.items())
    if (kUnsupported.contains(key)) {
      unsupported(at, key);
      if (key == "oneOf" && v.is_array()) {   // not strict: read as anyOf
        const uint32_t r = g_.add_rule();
        for (size_t i = 0; i < v.size(); ++i) g_.alt(r, {Grammar::ref(value(v[i], at + "/oneOf/" + std::to_string(i)))});
        return r;
      }
    }
  if (const auto it = s.find("$ref"); it != s.end()) {
    if (!it->is_string()) refuse(at, "\"$ref\" must be a string");
    return ref(it->get<std::string>(), at);
  }
  if (const auto it = s.find("const"); it != s.end()) return literal_alts({it->dump()});
  if (const auto it = s.find("enum"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"enum\" must be a non-empty array");
    std::vector<std::string> texts;
    for (const ojson& v : *it) texts.push_back(v.dump());
    return literal_alts(texts);
  }
  if (const auto it = s.find("anyOf"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"anyOf\" must be a non-empty array");
    const uint32_t r = g_.add_rule();
    for (size_t i = 0; i < it->size(); ++i)
      g_.alt(r, {Grammar::ref(value((*it)[i], at + "/anyOf/" + std::to_string(i)))});
    return r;
  }
  if (const auto it = s.find("allOf"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"allOf\" must be a non-empty array");
    if (it->size() == 1) return value((*it)[0], at + "/allOf/0");
    unsupported(at, "allOf");   // of more than one schema
    return any_value();
  }
  std::vector<std::string> types;
  if (const auto it = s.find("type"); it != s.end()) {
    if (it->is_string()) types.push_back(it->get<std::string>());
    else if (it->is_array())
      for (const ojson& t : *it) {
        if (!t.is_string()) refuse(at, "\"type\" must be a string or a list of strings");
        types.push_back(t.get<std::string>());
      }
    else refuse(at, "\"type\" must be a string or a list of strings");
  } else if (s.contains("properties") || s.contains("additionalProperties") || s.contains("required")) {
    types.push_back("object");
  } else if (s.contains("items") || s.contains("prefixItems") || s.contains("minItems") || s.contains("maxItems")) {
    types.push_back("array");
  } else if (s.contains("minLength") || s.contains("maxLength")) {
    types.push_back("string");
  }
  if (s.value("nullable", false) && std::ranges::find(types, std::string("null")) == types.end() && !types.empty())
    types.push_back("null");
  if (types.empty()) return any_value();
  if (types.size() == 1) return typed(types[0], s, at);
  const uint32_t r = g_.add_rule();
  for (const std::string& t : types) g_.alt(r, {Grammar::ref(typed(t, s, at))});
  return r;
}

uint32_t Compiler::typed(const std::string& type, const ojson& s, const std::string& at) {
  if (type == "string") return string_rule(bound(s, "minLength", false, at), bound(s, "maxLength", true, at));
  if (type == "number") return number();
  if (type == "integer") return integer();
  if (type == "boolean") return literal_alts({"true", "false"});
  if (type == "null") return literal_alts({"null"});
  if (type == "object") return object(s, at);
  if (type == "array") return array(s, at);
  refuse(at, "unknown type \"" + type + "\"");
}

uint32_t Compiler::object(const ojson& s, const std::string& at) {
  struct Member {
    std::string key;
    uint32_t value;
    bool required;
  };
  std::set<std::string> required;
  if (const auto it = s.find("required"); it != s.end()) {
    if (!it->is_array()) refuse(at, "\"required\" must be an array of strings");
    for (const ojson& k : *it) {
      if (!k.is_string()) refuse(at, "\"required\" must be an array of strings");
      required.insert(k.get<std::string>());
    }
  }
  std::vector<Member> members;
  if (const auto it = s.find("properties"); it != s.end()) {
    if (!it->is_object()) refuse(at, "\"properties\" must be an object");
    for (const auto& [key, sub] : it->items())
      members.push_back({key, value(sub, at + "/properties/" + key), required.contains(key)});
  }
  for (const std::string& k : required)   // named as required but given no schema: any value
    if (std::ranges::none_of(members, [&](const Member& m) { return m.key == k; }))
      members.push_back({k, any_value(), true});
  // the members beside the properties: none, any, or values of a schema
  uint32_t extra = Grammar::kNoRule;
  if (const auto it = s.find("additionalProperties"); it != s.end()) {
    if (it->is_boolean()) {
      if (it->get<bool>()) extra = any_value();
    } else {
      extra = value(*it, at + "/additionalProperties");
    }
  } else if (members.empty()) {
    extra = any_value();
  }
  const std::vector<Elem> sep = {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())};
  // rest[i][c]: members i.. with a separator before the first written when c (one has been written)
  std::vector<std::array<uint32_t, 2>> rest(members.size() + 1);
  for (int c = 0; c < 2; ++c) {
    const uint32_t r = g_.add_rule();
    g_.alt(r, {});
    if (extra != Grammar::kNoRule) {
      const uint32_t kv = g_.seq({Grammar::ref(string_rule(0, kInf)), Grammar::ref(ws()), g_.byte(':'),
                                  Grammar::ref(ws()), Grammar::ref(extra)});
      std::vector<Elem> one;
      if (c) one = sep;
      one.push_back(Grammar::ref(kv));
      // after the first extra member, the others each after a separator
      const uint32_t tail = opt_chain({sep[0], sep[1], sep[2], Grammar::ref(kv)}, kInf);
      one.push_back(Grammar::ref(tail));
      g_.alt(r, one);
    }
    rest[members.size()][c] = r;
  }
  for (size_t i = members.size(); i-- > 0;) {
    const Member& m = members[i];
    std::string key = ojson(m.key).dump();
    const uint32_t kv = g_.seq([&] {
      std::vector<Elem> e = g_.lit(key);
      e.push_back(Grammar::ref(ws()));
      e.push_back(g_.byte(':'));
      e.push_back(Grammar::ref(ws()));
      e.push_back(Grammar::ref(m.value));
      return e;
    }());
    for (int c = 0; c < 2; ++c) {
      const uint32_t r = g_.add_rule();
      std::vector<Elem> with;
      if (c) with = sep;
      with.push_back(Grammar::ref(kv));
      with.push_back(Grammar::ref(rest[i + 1][1]));
      g_.alt(r, with);
      if (!m.required) g_.alt(r, {Grammar::ref(rest[i + 1][c])});
      rest[i][c] = r;
    }
  }
  return g_.seq({g_.byte('{'), Grammar::ref(ws()), Grammar::ref(rest[0][0]), Grammar::ref(ws()), g_.byte('}')});
}

uint32_t Compiler::array(const ojson& s, const std::string& at) {
  std::vector<uint32_t> prefix;
  if (const auto it = s.find("prefixItems"); it != s.end()) {
    if (!it->is_array()) refuse(at, "\"prefixItems\" must be an array");
    for (size_t i = 0; i < it->size(); ++i) prefix.push_back(value((*it)[i], at + "/prefixItems/" + std::to_string(i)));
  }
  uint32_t min = bound(s, "minItems", false, at), max = bound(s, "maxItems", true, at);
  uint32_t item = Grammar::kNoRule;
  if (const auto it = s.find("items"); it != s.end()) {
    if (it->is_boolean() && !it->get<bool>()) max = std::min<uint32_t>(max, static_cast<uint32_t>(prefix.size()));
    else item = value(*it, at + "/items");
  } else {
    item = any_value();
  }
  if (item == Grammar::kNoRule && min > prefix.size()) refuse(at, "\"minItems\" is more than the items allowed");
  const std::vector<Elem> sep = {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())};
  // tail(j): elements j.. (1-based), element j after a separator when j > 1
  const uint32_t p = static_cast<uint32_t>(prefix.size());
  std::map<uint32_t, uint32_t> built;
  uint32_t loop = Grammar::kNoRule;   // the unbounded tail past the prefix and min: (sep item)*
  const auto tail = [&](auto&& self, uint32_t j) -> uint32_t {
    if (j > max || (j > p && item == Grammar::kNoRule)) return g_.seq({});
    if (j > p && j > min && max == kInf && j > 1) {
      if (loop == Grammar::kNoRule) loop = opt_chain({sep[0], sep[1], sep[2], Grammar::ref(item)}, kInf);
      return loop;
    }
    if (const auto it = built.find(j); it != built.end()) return it->second;
    std::vector<Elem> e;
    if (j > 1) e = sep;
    e.push_back(Grammar::ref(j <= p ? prefix[j - 1] : item));
    e.push_back(Grammar::ref(self(self, j + 1)));
    const uint32_t r = g_.add_rule();
    g_.alt(r, e);
    if (j > min) g_.alt(r, {});
    built[j] = r;
    return r;
  };
  const uint32_t body = tail(tail, 1);
  return g_.seq({g_.byte('['), Grammar::ref(ws()), Grammar::ref(body), Grammar::ref(ws()), g_.byte(']')});
}

// A schema's type is a plain string (string, or string | null): Qwen XML writes such a parameter as raw text.
bool string_typed(const ojson& s) {
  if (!s.is_object() || !s.contains("type")) return false;
  const ojson& t = s.at("type");
  if (t.is_string()) return t == "string";
  if (!t.is_array() || t.empty()) return false;
  bool has = false;
  for (const ojson& x : t) {
    if (x == "string") has = true;
    else if (x != "null") return false;
  }
  return has;
}

const ojson* tool_function(const ojson& tool) {
  if (!tool.is_object()) return nullptr;
  const ojson& fn = tool.contains("function") ? tool.at("function") : tool;
  if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) return nullptr;
  return &fn;
}

const ojson& tool_parameters(const ojson& fn) {
  static const ojson kEmpty = ojson::object();
  return fn.contains("parameters") ? fn.at("parameters") : kEmpty;
}

// Qwen XML: one strict tool's parameters, each `<parameter=KEY>\nVALUE\n</parameter>\n` in the schema's order.
uint32_t qwen_params(Compiler& c, Grammar& g, const ojson& params, const std::string& at) {
  if (!params.is_object()) c.refuse(at, "a tool's parameters must be an object schema");
  std::set<std::string> required;
  if (const auto it = params.find("required"); it != params.end() && it->is_array())
    for (const ojson& k : *it)
      if (k.is_string()) required.insert(k.get<std::string>());
  std::vector<Elem> seq;
  if (const auto it = params.find("properties"); it != params.end() && it->is_object()) {
    for (const auto& [key, sub] : it->items()) {
      const std::string where = at + "/properties/" + key;
      std::vector<Elem> p = g.lit("<parameter=" + key + ">\n");
      if (string_typed(sub)) {
        // raw text up to the close: an enum or const of strings as its raw texts
        std::vector<std::string> raw;
        for (const char* k : {"enum", "const"})
          if (sub.contains(k)) {
            const ojson& v = sub.at(k);
            for (const ojson& x : v.is_array() ? v : ojson::array({v}))
              if (x.is_string()) raw.push_back(x.get<std::string>() + "\n</parameter>");
          }
        for (const char* k : {"minLength", "maxLength"})
          if (sub.contains(k)) c.unsupported(where, k);
        for (const auto& [k, v] : sub.items())
          if (kUnsupported.contains(k)) c.unsupported(where, k);
        p.push_back(Grammar::ref(raw.empty() ? c.until("\n</parameter>") : c.literal_alts(raw)));
        p.push_back(g.byte('\n'));
      } else {
        p.push_back(Grammar::ref(c.value(sub, where)));
        const std::vector<Elem> close = g.lit("\n</parameter>\n");
        p.insert(p.end(), close.begin(), close.end());
      }
      const uint32_t r = g.add_rule();
      g.alt(r, p);
      if (!required.contains(key)) g.alt(r, {});
      seq.push_back(Grammar::ref(r));
    }
  }
  return g.seq(seq);
}

}  // namespace

void check_schema(const ojson& schema, bool strict, const std::string& where) {
  Grammar g;
  Compiler c(g, schema, strict, where);
  g.set_root(c.value(schema, ""));
}

void read_response_format(const ojson& rf, StructuredOutput& out) {
  if (rf.is_null()) return;
  if (!rf.is_object() || !rf.contains("type") || !rf.at("type").is_string())
    throw SchemaError("response_format must be an object with a type");
  const std::string type = rf.at("type").get<std::string>();
  if (type == "text") return;
  if (type == "json_object") {
    out.json = true;
    out.schema = nullptr;
    return;
  }
  if (type != "json_schema") throw SchemaError("response_format.type must be text, json_object or json_schema");
  const auto js = rf.find("json_schema");
  if (js == rf.end() || !js->is_object()) throw SchemaError("response_format.json_schema must be an object");
  out.json = true;
  out.strict = js->contains("strict") && js->at("strict").is_boolean() && js->at("strict").get<bool>();
  out.schema = js->contains("schema") ? js->at("schema") : ojson(nullptr);
  if (!out.schema.is_null()) check_schema(out.schema, out.strict, "response_format.json_schema.schema");
}

void read_output_format(const ojson& f, StructuredOutput& out) {
  if (f.is_null()) return;
  if (!f.is_object() || f.value("type", "") != "json_schema" || !f.contains("schema"))
    throw SchemaError("output_config.format must be {\"type\": \"json_schema\", \"schema\": ...}");
  out.json = true;
  out.strict = true;
  out.schema = f.at("schema");
  check_schema(out.schema, true, "output_config.format.schema");
}

void read_strict_tools(const ojson& tools, StructuredOutput& out) {
  if (!tools.is_array()) return;
  for (size_t i = 0; i < tools.size(); ++i) {
    const ojson* fn = tool_function(tools[i]);
    if (!fn || !fn->contains("strict") || !fn->at("strict").is_boolean() || !fn->at("strict").get<bool>()) continue;
    const std::string where = "tool " + fn->at("name").get<std::string>() + "'s parameters";
    const ojson& params = tool_parameters(*fn);
    // the arguments as both call syntaxes write them: a JSON object, and Qwen XML's parameters
    check_schema(params, true, where);
    Grammar g;
    Compiler c(g, params, true, where);
    g.set_root(qwen_params(c, g, params, ""));
    out.strict_tools.push_back(fn->at("name").get<std::string>());
  }
}

std::string output_grammar_key(const OutputSpec& s) {
  ojson k = {{"json", s.out.json},
             {"schema", s.out.schema},
             {"strict", s.out.strict},
             {"strict_tools", s.out.strict_tools},
             {"calls", static_cast<int>(s.calls)},
             {"calls_allowed", s.calls_allowed},
             {"starts_thinking", s.starts_thinking},
             {"opens_thinking", s.opens_thinking},
             {"eos", s.markers.eos}};
  for (const auto& [name, m] : {std::pair{"think_open", s.markers.think_open}, {"think_close", s.markers.think_close},
                                {"call_open", s.markers.call_open}, {"call_close", s.markers.call_close}})
    k[name] = m ? ojson(*m) : ojson(nullptr);
  // the strict tools' names and schemas (the rest of the tools only by name)
  ojson tools = ojson::array();
  if (s.tools.is_array())
    for (const ojson& t : s.tools)
      if (const ojson* fn = tool_function(t)) {
        const std::string name = fn->at("name").get<std::string>();
        const bool strict = std::ranges::find(s.out.strict_tools, name) != s.out.strict_tools.end();
        tools.push_back({name, strict ? tool_parameters(*fn) : ojson(nullptr)});
      }
  k["tools"] = tools;
  return k.dump();
}

std::shared_ptr<const grammar::Grammar> output_grammar(const OutputSpec& spec) {
  auto g = std::make_shared<Grammar>();
  const ojson kNull;
  const ojson& root_schema = spec.out.json && !spec.out.schema.is_null() ? spec.out.schema : kNull;
  Compiler c(*g, root_schema, spec.out.strict, "response_format.json_schema.schema");
  const OutputMarkers& mk = spec.markers;
  const uint32_t lead = c.ws_bounded(8);

  // one call after its open marker
  uint32_t call = Grammar::kNoRule;
  const bool calls = spec.calls_allowed && mk.call_open && mk.call_close;
  if (calls) {
    const Elem close = g->marker({*mk.call_close});
    std::vector<const ojson*> fns;
    if (spec.tools.is_array())
      for (const ojson& t : spec.tools)
        if (const ojson* fn = tool_function(t)) fns.push_back(fn);
    const auto strict = [&](const ojson& fn) {
      return std::ranges::find(spec.out.strict_tools, fn.at("name").get<std::string>()) != spec.out.strict_tools.end();
    };
    const bool any_strict = std::ranges::any_of(fns, [&](const ojson* fn) { return strict(*fn); });
    call = g->add_rule();
    if (!any_strict || spec.calls == CallSyntax::None) {
      g->alt(call, {g->free({*mk.call_close}), close});
    } else if (spec.calls == CallSyntax::QwenXml) {
      const uint32_t names = g->add_rule();
      const uint32_t tail_ws = c.ws_bounded(4);
      for (const ojson* fn : fns) {
        const std::string name = fn->at("name").get<std::string>();
        Compiler tc(*g, tool_parameters(*fn), true, "tools." + name + ".parameters");
        std::vector<Elem> e = g->lit(name + ">");
        if (strict(*fn)) {
          e.push_back(g->byte('\n'));
          e.push_back(Grammar::ref(qwen_params(tc, *g, tool_parameters(*fn), "")));
          const std::vector<Elem> end = g->lit("</function>");
          e.insert(e.end(), end.begin(), end.end());
          e.push_back(Grammar::ref(tail_ws));
        } else {
          e.push_back(g->free({*mk.call_close}));
        }
        e.push_back(close);
        g->alt(names, e);
      }
      std::vector<Elem> e = g->lit("\n<function=");
      e.push_back(Grammar::ref(names));
      g->alt(call, e);
    } else {   // hermes JSON: {"name": NAME, "arguments": ARGS}
      const uint32_t names = g->add_rule();
      const uint32_t ws = c.ws();
      for (const ojson* fn : fns) {
        const std::string name = fn->at("name").get<std::string>();
        Compiler tc(*g, tool_parameters(*fn), true, "tools." + name + ".parameters");
        std::vector<Elem> e = g->lit(ojson(name).dump());
        e.push_back(Grammar::ref(ws));
        e.push_back(g->byte(','));
        e.push_back(Grammar::ref(ws));
        const std::vector<Elem> args = g->lit("\"arguments\"");
        e.insert(e.end(), args.begin(), args.end());
        e.push_back(Grammar::ref(ws));
        e.push_back(g->byte(':'));
        e.push_back(Grammar::ref(ws));
        e.push_back(Grammar::ref(strict(*fn) ? tc.value(tool_parameters(*fn), "") : c.any_value()));
        g->alt(names, e);
      }
      std::vector<Elem> e = {Grammar::ref(lead), g->byte('{'), Grammar::ref(ws)};
      const std::vector<Elem> nm = g->lit("\"name\"");
      e.insert(e.end(), nm.begin(), nm.end());
      for (const Elem x : {Grammar::ref(ws), g->byte(':'), Grammar::ref(ws), Grammar::ref(names), Grammar::ref(ws),
                           g->byte('}'), Grammar::ref(c.ws_bounded(4)), close})
        e.push_back(x);
      g->alt(call, e);
    }
  }

  const Elem eos = g->marker(mk.eos);
  uint32_t answer = g->add_rule();
  if (spec.out.json) {
    const uint32_t value = spec.out.schema.is_null() ? c.any_object() : c.value(spec.out.schema, "");
    g->alt(answer, {Grammar::ref(lead), Grammar::ref(value), Grammar::ref(lead), eos});
    if (calls) {   // calls in place of the JSON: each followed by another or the EOS
      const uint32_t after = g->add_rule();
      g->alt(after, {Grammar::ref(lead), g->marker({*mk.call_open}), Grammar::ref(call), Grammar::ref(after)});
      g->alt(after, {Grammar::ref(lead), eos});
      g->alt(answer, {Grammar::ref(lead), g->marker({*mk.call_open}), Grammar::ref(call), Grammar::ref(after)});
    }
  } else if (calls) {   // free text, its calls held to their tools
    std::vector<uint32_t> stop = mk.eos;
    stop.push_back(*mk.call_open);
    g->alt(answer, {g->free(stop), g->marker({*mk.call_open}), Grammar::ref(call), Grammar::ref(answer)});
    g->alt(answer, {g->free(stop), eos});
  } else {
    g->alt(answer, {g->free({})});
  }

  std::vector<Elem> root;
  if (spec.starts_thinking && mk.think_close) {
    // with a JSON answer the reasoning may not end the reply
    std::vector<uint32_t> stop = spec.out.json ? mk.eos : std::vector<uint32_t>{};
    stop.push_back(*mk.think_close);
    root = {g->free(stop), g->marker({*mk.think_close})};
  } else if (spec.opens_thinking && mk.think_open && mk.think_close) {
    const uint32_t think = g->add_rule();
    g->alt(think, {});
    g->alt(think, {Grammar::ref(lead), g->marker({*mk.think_open}), g->free({*mk.think_close}),
                   g->marker({*mk.think_close})});
    root = {Grammar::ref(think)};
  }
  root.push_back(Grammar::ref(answer));
  g->set_root(g->seq(root));
  g->finish();
  return g;
}

}  // namespace server
