#pragma once
// An enum's values as text, by static reflection (C++26 P2996 + P3394 annotations, -freflection): one spelling per
// enumerator - its identifier, or the Name annotation where the text differs (`Ssd [[=Name("ssd")]]`) - so the parser,
// the names a log or a file writes, --help's value list and a refusal's list all read the enum (cli/flags.h takes an
// enum-typed flag this way). A Name may carry what the value does, for a refusal that explains the choices:
//   enum_name(e)             the spelling; an unnamed value (a C enum's out-of-range code) is nullptr
//   enum_parse<E>(s)         the enumerator spelled s, or none
//   enum_spellings<E>(", ", " or ")   "a, b or c" in declaration order ("a|b|c" with "|", "|")
//   enum_choices<E>()        "a (what a does), b (...) or c (...)" from the Names' `about`
#include <meta>
#include <optional>
#include <string>
#include <string_view>

namespace common {

struct Name {
  const char* text;
  const char* about;   // what the value does, as a refusal lists it; "" none
  consteval Name(std::string_view t, std::string_view a = "")
      : text(std::define_static_string(t)), about(std::define_static_string(a)) {}
};

template <class E>
consteval auto enumerators() {
  return std::define_static_array(std::meta::enumerators_of(^^E));
}

consteval Name enum_annotation(std::meta::info m) {
  for (std::meta::info a : std::meta::annotations_of_with_type(m, ^^Name)) return std::meta::extract<Name>(a);
  return Name(std::meta::identifier_of(m));
}

template <class E>
constexpr const char* enum_name(E e) {
  template for (constexpr std::meta::info m : enumerators<E>()) {
    if (e == [:m:]) return enum_annotation(m).text;
  }
  return nullptr;
}

template <class E>
constexpr std::optional<E> enum_parse(std::string_view s) {
  template for (constexpr std::meta::info m : enumerators<E>()) {
    if (s == enum_annotation(m).text) return [:m:];
  }
  return std::nullopt;
}

template <class E>
std::string enum_spellings(std::string_view sep, std::string_view last) {
  constexpr size_t n = enumerators<E>().size();
  std::string out;
  size_t i = 0;
  template for (constexpr std::meta::info m : enumerators<E>()) {
    if (i++ > 0) out += i == n ? last : sep;
    out += enum_annotation(m).text;
  }
  return out;
}

template <class E>
std::string enum_choices() {
  constexpr size_t n = enumerators<E>().size();
  std::string out;
  size_t i = 0;
  template for (constexpr std::meta::info m : enumerators<E>()) {
    constexpr Name name = enum_annotation(m);
    if (i++ > 0) out += i == n ? " or " : ", ";
    out += std::string(name.text) + " (" + name.about + ")";
  }
  return out;
}

}  // namespace common
