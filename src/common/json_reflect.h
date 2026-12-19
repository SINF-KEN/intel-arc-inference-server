#pragma once
// A config.json object held to a struct of wanted values by static reflection (C++26 P2996, -freflection).
//
// The struct mirrors the JSON: one member per key, named as the key, in the order the checks run. A member without an
// initializer is a required key; one with an initializer may be absent (the class default the engine is written for,
// so the initializer is also the wanted value unless the caller's `want` says otherwise). `expect` walks the members
// in declaration order and calls `fail` (which throws) at the first key that is absent when required, of the wrong
// type, or not the wanted value, naming the key and both values:
//   uint32_t      a non-negative integer    'k' is 7, the descriptor says 8
//   double        a number                  'k' is 4.000000, the descriptor says 5.000000
//   bool                                    'k' is true, the descriptor needs false
//   std::string                             'k' is 'gelu', the descriptor needs 'silu'
//   a struct      a nested object, held member by member
// `Show` names the value found when it has the wrong type ('k' is 'x', not a non-negative integer); without it the
// refusal reads 'k' is missing or not a non-negative integer.
//
// `read` takes an object's keys into such a struct where the config's values ARE the descriptor's (a drafter's widths):
// uint32_t, double and bool members, or a std::optional of one. A member without an initializer is a required key;
// one with an initializer keeps it when the key is absent or null, a std::optional stays empty. A value of the wrong
// type calls `fail`: 'k' is missing or not a non-negative integer (a number, a boolean).
#include <cmath>
#include <cstdint>
#include <meta>
#include <optional>
#include <string>
#include <type_traits>

#include "common/json.h"

namespace common::json {

// A value as a refusal names it: strings in single quotes, numbers as std::to_string writes them.
inline std::string show(const Value& v) {
  if (v.is_null()) return "null";
  if (v.is_bool()) return v.boolean() ? "true" : "false";
  if (v.is_string()) return "'" + v.str() + "'";
  if (v.is_number()) return std::to_string(v.num());
  return v.is_array() ? "[...]" : "{...}";
}

template <bool Show = false, class T, class Fail>
void expect(const Value& o, const T& want, const Fail& fail) {
  template for (constexpr std::meta::info m : std::define_static_array(
                    std::meta::nonstatic_data_members_of(^^T, std::meta::access_context::unchecked()))) {
    using M = typename[:std::meta::type_of(m):];
    constexpr bool may_be_absent = std::meta::has_default_member_initializer(m);
    const std::string name(std::meta::identifier_of(m));
    const std::string k = "'" + name + "'";
    const Value* v = o.find(name);
    const M& w = want.[:m:];
    const std::string found = v ? show(*v) : std::string("absent");
    if (!v && may_be_absent) {
      // the class default: nothing to hold
    } else if constexpr (std::is_same_v<M, uint32_t>) {
      if (!v || !v->is_number() || v->num() < 0 || v->num() != std::floor(v->num()) || v->num() > 4294967295.0)
        fail(Show ? k + " is " + found + ", not a non-negative integer" : k + " is missing or not a non-negative integer");
      else if (uint32_t(v->num()) != w)
        fail(k + " is " + std::to_string(uint32_t(v->num())) + ", the descriptor says " + std::to_string(w));
    } else if constexpr (std::is_same_v<M, double>) {
      if (!v || !v->is_number() || v->num() != w) fail(k + " is " + found + ", the descriptor says " + std::to_string(w));
    } else if constexpr (std::is_same_v<M, bool>) {
      if (!v || !v->is_bool())
        fail(Show ? k + " is " + found + ", not a boolean" : k + " is not a boolean");
      else if (v->boolean() != w)
        fail(k + " is " + (v->boolean() ? "true" : "false") + ", the descriptor needs " + (w ? "true" : "false"));
    } else if constexpr (std::is_same_v<M, std::string>) {
      if (!v || !v->is_string() || v->str() != w)
        fail(k + " is " + (Show ? found : v && v->is_string() ? "'" + v->str() + "'" : std::string("absent")) +
             ", the descriptor needs '" + w + "'");
    } else {
      static_assert(std::is_class_v<M>, "expect: a member is uint32_t, double, bool, std::string or a struct");
      if (!v || !v->is_object())
        fail(k + " is missing or not an object");
      else
        expect<Show>(*v, w, fail);
    }
  }
}

template <class M>
struct read_value {
  using type = M;
};
template <class V>
struct read_value<std::optional<V>> {
  using type = V;
};

template <class T, class Fail>
T read(const Value& o, const Fail& fail) {
  T out{};
  template for (constexpr std::meta::info m : std::define_static_array(
                    std::meta::nonstatic_data_members_of(^^T, std::meta::access_context::unchecked()))) {
    using M = typename[:std::meta::type_of(m):];
    using V = typename read_value<M>::type;
    constexpr bool may_be_absent = !std::is_same_v<M, V> || std::meta::has_default_member_initializer(m);
    const std::string name(std::meta::identifier_of(m));
    const Value* v = o.find(name);
    if (v && v->is_null()) v = nullptr;   // null is absent (transformers writes an unset value as null)
    bool typed = false;
    V got{};
    const char* kind = "a boolean";
    if constexpr (std::is_same_v<V, uint32_t>) {
      kind = "a non-negative integer";
      typed = v && v->is_number() && v->num() >= 0 && v->num() == std::floor(v->num()) && v->num() <= 4294967295.0;
      if (typed) got = uint32_t(v->num());
    } else if constexpr (std::is_same_v<V, double>) {
      kind = "a number";
      typed = v && v->is_number();
      if (typed) got = v->num();
    } else {
      static_assert(std::is_same_v<V, bool>, "read: a member is uint32_t, double, bool or a std::optional of one");
      typed = v && v->is_bool();
      if (typed) got = v->boolean();
    }
    if (!v && may_be_absent) {
      // the initializer, or an empty optional
    } else if (!typed) {
      fail("'" + name + "' is missing or not " + kind);
    } else {
      out.[:m:] = std::move(got);
    }
  }
  return out;
}

}  // namespace common::json
