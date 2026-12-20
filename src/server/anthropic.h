#pragma once
// The Anthropic Messages API (POST /v1/messages and /v1/messages/count_tokens) over the chat request path. A Messages
// request becomes the chat Request the OpenAI route builds - the same messages, tools, template, tool-call parser,
// reasoning split, images, prefix cache and sampling - and the run's output goes back as content blocks: the reply
// object, or the stream's events. Pure host code; tested by tests/server/anthropic_test.cc against the request bodies
// of tests/golden/messages.
//
// The request, as Claude Code and opencode send it:
//   system           a string or text blocks, one system message (blocks joined with a blank line)
//   messages         string or block content: text, image (a base64 source), tool_use (an assistant's call: its id,
//                    name and input), tool_result (a user's answer to a call: a string or text and image blocks,
//                    is_error), thinking / redacted_thinking (an assistant's earlier reasoning, sent back). A user
//                    message's tool_result blocks become tool messages, in order, before its other blocks; adjacent
//                    text blocks are joined with a blank line.
//   tools            name, description, input_schema -> the OpenAI function tools; tool_choice auto, any (OpenAI's
//                    required), tool (a named function) or none (Request::ToolChoice)
//   max_tokens, stop_sequences, temperature, top_p, top_k, metadata (ignored)
//   thinking         disabled turns the model's reasoning off; enabled (with its budget_tokens as the reasoning
//                    budget), adaptive or absent leave it to the model's default; display "omitted" returns the
//                    thinking blocks without their text
// Any other field (cache_control, betas, service_tier ...) is ignored, never refused.
//
// Thinking blocks the server writes are signed (server/thinking_sign.h). A block sent back is restored through the
// caller's ThinkingRestore: from its exact ids, from its text, or dropped. Which earlier turns keep their reasoning in
// the prompt is the model's chat template's choice, as for an OpenAI request with reasoning_content.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/openai.h"
#include "server/toolcall.h"

namespace server {

// An assistant turn's thinking block as the client sent it back.
struct ThinkingIn {
  std::string text, signature;
  bool redacted = false;   // a redacted_thinking block (never written by this server)
};
// What the prompt keeps of it: its text, and its exact ids when the format writes them as they are; keep false drops
// the block.
struct ThinkingKept {
  bool keep = false;
  std::string text;
  std::vector<uint32_t> ids;
};
using ThinkingRestore = std::function<ThinkingKept(const ThinkingIn&)>;

// A Messages request as the chat Request (chat and messages_api set). Throws BadRequest naming the field.
Request parse_messages(const std::string& body, const Sampling& defaults, const ThinkingRestore& restore);

// The Messages API's error body, {"type": "error", "error": {"type": ..., "message": ...}}, and its HTTP status, for
// the server's own status: 400 invalid_request_error, 403 permission_error, 404 not_found_error, 413
// request_too_large, 429 rate_limit_error, 503 (busy, loading) 529 overloaded_error, any other api_error.
std::string messages_error_body(int status, const std::string& message);
int messages_status(int status);

// The reply's stop_reason and stop_sequence from the run's finish reason and the stop string that ended it (empty:
// none): "stop" with a stop string is stop_sequence, "stop" otherwise end_turn, "length" and "timeout" max_tokens,
// "tool_calls" tool_use.
struct StopReason {
  std::string reason;
  std::optional<std::string> sequence;
};
StopReason stop_reason(const std::string& finish_reason, const std::string& stop_sequence);

// The usage object: input_tokens the prompt ids the prefix cache did not hold, cache_read_input_tokens those it did,
// cache_creation_input_tokens 0, output_tokens the generated ids.
nlohmann::ordered_json messages_usage(const Usage& u);

// The tool_use block's id for a call id the parser wrote ("call_<hex>" -> "toolu_<hex>").
std::string tool_use_id(const std::string& call_id);

// The non-streamed reply: content blocks in order (thinking with its signature, text, tool_use with the parsed input).
std::string message_body(const std::string& id, const std::string& model, const ParsedOutput& parsed,
                         const std::string& signature, bool omit_thinking, const StopReason& stop, const Usage& u);

// One streamed reply's events (SSE "event: <type>\ndata: <json>\n\n"): message_start, each block's
// content_block_start / content_block_delta / content_block_stop, then message_delta and message_stop.
class MessagesStream {
 public:
  // The thinking block's signature, over the ids generated up to its end (empty when none came) and its text.
  using Sign = std::function<std::string(const std::vector<uint32_t>& ids, const std::string& text)>;
  MessagesStream(std::string id, std::string model, bool omit_thinking, Sign sign);

  std::string start();
  // A delta of the run: thinking, text or a whole tool call. The delta that ends the reasoning carries the ids up to
  // it (Delta::reasoning_ids): the thinking block's signature covers them.
  std::string delta(const Delta& d);
  // The open block closed (a thinking block still open is signed over `out_ids`, the run's), message_delta and
  // message_stop.
  std::string end(const StopReason& stop, const Usage& u, const std::vector<uint32_t>& out_ids);
  static std::string ping();
  static std::string error(int status, const std::string& message);

 private:
  enum class Block { None, Thinking, Text, Tool };
  std::string open(Block kind, nlohmann::ordered_json block);
  std::string close(const std::vector<uint32_t>* ids);

  std::string id_, model_;
  bool omit_thinking_;
  Sign sign_;
  Block block_ = Block::None;
  int index_ = -1;
  std::string thinking_;               // the open thinking block's text
  std::vector<uint32_t> reasoning_ids_;
};

}  // namespace server
