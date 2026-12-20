#pragma once

// How the server reads a model's chat requests and outputs - the per-model choice
// behind one Server. b70-serve picks it from config.json's model_type; the request path asks
// it, never the model name.
//
//   Qwen        Qwen3.8 (and anything not listed): the template reads
//               enable_thinking only; the output opens with reasoning when the prompt ends
//               in "<think>\n"; tool calls are Qwen XML (server/toolcall.h).
//   Kolibri     Kolibri-1 (model_type kolibri1): ChatML; the template also reads the
//               request's chat_template_kwargs (reasoning_effort none | minimal | low | medium |
//               high | xhigh | max, enable_thinking, preserve_thinking); the MODEL opens its
//               reasoning with <think> (the prompt never ends in it), so the output parser keys
//               reasoning on the output; tool calls are hermes JSON in <tool_call>
//               (server/toolcall_kolibri.h). The template concatenates content as a string, so a
//               message's list of text parts is joined with "\n" first (vLLM's "string" content
//               format). EOS [127906, 127901] and the sampling defaults (generation_config.json:
//               T 1.0, top-p 0.97, top-k 128 - Options::sampling_defaults) are b70-serve's.
//   Inkling     Inkling 2 Mini (model_type inkling2_loop): the template reads the request's
//               chat_template_kwargs - reasoning_effort (none | minimal | low | medium | high | xhigh | max, or
//               a number in [0, 0.99]; the template's default 0.9), which it writes into a system message;
//               enable_thinking false (top-level or a kwarg) is effort none unless the request names one. The
//               template has no generation prompt and no hard "thinking off": at effort 0 the model still opens a
//               thinking block first (and reopens one after an empty, closed one), so with thinking off
//               (enable_thinking false, or effort none / 0) the server ends the prompt in an open text block
//               (inkling_prompt_end) and the reply is the answer; a call block may follow it. Otherwise the model
//               opens its own blocks, so the parser keys reasoning on the output (server/toolcall_inkling2.h). Content
//               parts are the template's own. EOS 200006 (<|content_model_end_sampling|>) and the sampling
//               defaults (generation_config.json) are b70-serve's.
//   Qwen4       Qwen4-35B-A3B / Qwen4-27B (model_type qwen4_moe, qwen4 and their _text forms): the release's own encoder
//               (server/chat_qwen4.h), not the Jinja template - the prompt in pieces, message data encoded as plain
//               text; reasoning effort xhigh | high | low | off and preserve_thinking; the prompt ends in "<think>"
//               (no newline) and the output opens with reasoning, or in "<think></think>" with effort off; tool calls
//               are Qwen XML (server/toolcall.h).

#include <memory>
#include <string>

#include <nlohmann/json.hpp>

#include "server/toolcall.h"

namespace server {

struct ChatFormat {
  enum class Kind { Qwen, Kolibri, Inkling, Qwen4 };
  Kind kind = Kind::Qwen;

  // config.json's model_type -> the format; anything but "kolibri1", "inkling2_loop" and Qwen4's reads as Qwen.
  static ChatFormat for_model_type(const std::string& model_type);
  static ChatFormat kolibri() { return ChatFormat{Kind::Kolibri}; }
  static ChatFormat inkling() { return ChatFormat{Kind::Inkling}; }
  static ChatFormat qwen4() { return ChatFormat{Kind::Qwen4}; }
  const char* name() const;
  // The request's chat_template_kwargs reach the template beside enable_thinking.
  bool template_kwargs() const { return kind == Kind::Kolibri || kind == Kind::Inkling; }
  // The template reads every message's content as a string (Kolibri-1).
  bool string_content() const { return kind == Kind::Kolibri; }
};

// The messages as this format's template reads them: with string_content(), a content that is a
// list of text parts becomes their texts joined with "\n" (vLLM's "string" content format); otherwise the messages
// unchanged.
nlohmann::ordered_json template_messages(const ChatFormat& format, const nlohmann::ordered_json& messages);

// The request's chat_template_kwargs that this format reads, checked before anything runs
// (a bad value is the client's error, a 400): Kolibri's reasoning_effort (a string of its seven, or null) and preserve_thinking (a bool);
// Inkling's reasoning_effort (one of its seven names, a number in [0, 0.99], or null).
// Throws std::invalid_argument naming the field.
void check_template_kwargs(const ChatFormat& format, const nlohmann::json& kwargs);

// The kwargs this format's template gets for a request - its chat_template_kwargs, and the OpenAI top-level
// `reasoning_effort` (null: absent) mapped where a format has one. Kolibri-1: the template's own `reasoning_effort` variable (one of its seven efforts, else
// std::invalid_argument), unless the kwargs name it. Inkling: the same (one of its seven names or a number in [0, 0.99]),
// and `enable_thinking` false (`thinking`, the request's) is effort none where neither names an effort. Every other
// format: the kwargs unchanged (reasoning_effort ignored, as before).
nlohmann::json request_template_kwargs(const ChatFormat& format, const nlohmann::json& kwargs,
                                       const nlohmann::json& reasoning_effort, bool thinking = true);

// What the server appends to Inkling's rendered prompt: with thinking off - `thinking` (the template's enable_thinking)
// false, or `kwargs` (request_template_kwargs') reasoning_effort none or 0 - an open text block
// "<|message_model|><|content_text|>", the start the template writes for an assistant message without reasoning;
// otherwise nothing. Every other format: nothing.
std::string inkling_prompt_end(const ChatFormat& format, const nlohmann::json& kwargs, bool thinking);

// The built-in loop default: the presence penalty of a sampled request when neither --override-generation-config nor
// the request names presence_penalty (server::with_loop_default), by the model
// card's recommended settings where it gives them: the Qwen formats (Qwen3.8, Qwen3.8-Flash-Next, Qwen4) 1.5 with
// thinking off and 0 with it on, as their cards list for the two modes. Kolibri-1's and Inkling 2 Mini's cards name
// none (Kolibri-1's suggests a penalty against repetition, Inkling's notes reasoning loops): 0.5, a third of the Qwen
// value, in both modes. `thinking`: the output opens in the model's reasoning (GuardTags::starts_thinking).
float default_presence_penalty(const ChatFormat& format, bool thinking);
// b70-serve's startup line for it: the resolved presence default and its source - the override's value when
// `override_presence` (--override-generation-config names presence_penalty), else the model's built-in one.
std::string loop_default_line(const ChatFormat& format, bool override_presence, float override_value);

// The parser of one chat request's output. `prompt` is the rendered prompt (its ending says
// whether the output opens with reasoning), `kwargs` the request's chat_template_kwargs,
// `tools` its tools (they type the call arguments). Tools absent, null or an empty array: no call is parsed, the call
// markup is content (OutputParser::set_parse_calls), as vLLM reads a request without tools.
std::unique_ptr<OutputParser> make_output_parser(const ChatFormat& format, const std::string& prompt,
                                                 const nlohmann::json& kwargs,
                                                 const nlohmann::json& tools);

}  // namespace server
