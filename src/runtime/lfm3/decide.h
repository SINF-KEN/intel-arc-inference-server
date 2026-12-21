#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "runtime/lfm3/sequence.h"
#include "tokenizer/tokenizer.h"

// The host side of b70-serve's decision routes for d1-2B and d1-Omni-2B (POST /v1/systemone, /v1/decisions): a
// request `{"state", "questions": {name: question}, "read_kwargs", "media"}` in, its sequences for the pass out
// (plan), and the pass's rows back in as `{"answers": {name: answer}, "usage"}` (answer). The behaviour is d1's own host code at the
// checkpoints' pinned revisions (api.py, runner.py, prompt.py, attention.pack_set, pointer.py, calibration.py,
// json_spans.py, grid.py, parsing.py), restated:
//
// - the prompt: BOS, the user turn with the state (a string as it is, any other JSON value as Python's json.dumps
//   with indent 2) and "QUESTION:", then the first question's block, the assistant turn and its "<think></think>";
//   every special token of the tokenizer inside the caller's text broken by a zero-width space;
// - `set` packing: up to the checkpoint's d1_set_size questions (read_kwargs.set_size) after one state, each further
//   one opened by "QUESTION:", each answered at its slot rows;
// - readouts: an option's probability the softmax over its options' best form (max over its ids) through the
//   calibration's temperature (noul, choice, score); a multiple choice an independent yes/no a option, an estimate a
//   grid read on number tokens or option codes, both through calibration.json's tables; a text / number / date read
//   by the pointer over the state's rows (the start and end slots' hidden against the state rows, scaled by
//   1 / sqrt(hidden), row 0 for nothing), its span within 512 / 32 / 32 tokens;
// - the answers: d1's keys and values (noul's P(yes); a choice's pick, confidence and probabilities; a score's level,
//   confidence, probabilities and legend; ...);
// - audio (d1-Omni-2B, whose config names an audio encoder): the request's `media` clips head the user turn before
//   the state, a spoken question's clip stands in its block where its instructions' text would (d1's runner and
//   media.Reader), each as `<|vision_start|>` + `<|audio|>` x its encoder rows + `<|vision_end|>`. A clip is
//   {"type": "input_audio", "input_audio": {"data": base64, "format": "wav" | "mp3" | "flac"}} or d1's decoded form
//   {"type": "audio", "audio": [samples] or [[channel], ...], "sampling_rate": N}; it is decoded and resampled to
//   16 kHz mono here (audio/decode.h, audio/resample.h) and its rows counted as d1's extractor counts them
//   (audio/log_mel.h); the server encodes the plan's clips and fills each sequence's media rows before the pass.
//
// Refused with a Refused (the route's 400): the picture questions (box, boxes), pictures and video in media (no
// vision tower in the engine), audio on a checkpoint without an audio encoder (d1-2B), a clip path (the server reads
// no files), a clip that does not decode or passes audio::kMaxClipSeconds, more than kMaxRequestAudioSeconds of audio
// in one request, more than kMaxQuestions questions, more than kMaxOptions options, a sequence past the pass's
// kPassRows rows, and every question d1 itself refuses.
namespace runtime::lfm3 {

struct Refused : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

inline constexpr size_t kMaxQuestions = 512;   // a request's questions
inline constexpr size_t kMaxOptions = 256;     // a choice's options (a multiple choice's too)
inline constexpr double kMaxRequestAudioSeconds = 1800;   // a request's clips together, each at its own rate

// One question as d1 reads it (prompt.as_question): its kind, its own JSON, and its code slots' readout.
struct Question {
  enum Kind { Noul, Choice, Multiple, Score, Estimate, Read } kind;
  std::string name, type;                      // type: noul, choice, score, number (estimate or read), text, date
  nlohmann::ordered_json instructions, criteria, unit;
  std::vector<std::string> options;            // a choice's names, a score's levels
  std::vector<double> grid;                    // an estimate's values
  bool on_numbers = false;                     // ... read on the tokenizer's numbers (else on option codes)
  std::vector<std::vector<uint32_t>> groups;   // a code slot's options: each option's ids, max-pooled
  std::vector<uint32_t> asked;                 // those ids, each once (the pass's head ids)
  std::string bucket;                          // the calibration's temperature bucket; empty: not tempered
  std::optional<uint32_t> spoken;              // a spoken question's clip (Plan::clips); instructions: its item
};

// A request planned: its questions, its sequences (one pass each) and where each slot sits.
struct Plan {
  struct Slot {
    uint32_t question, index, row;   // question, its slot (a read's start 0 and end 1, a multiple choice's option)
    bool read;
  };
  struct Clip {
    std::vector<float> samples;   // 16 kHz mono, the log-mel front end's input
    uint32_t rows = 0;            // its encoder rows (audio::tokens): the <|audio|> run it fills
  };
  struct Run {
    uint32_t clip, row;   // a clip's <|audio|> run in a sequence: its first row (clips[clip].rows long)
  };
  struct Group {
    std::vector<Run> runs;                                              // in sequence order
    std::vector<Slot> slots;                                            // in question order
    std::vector<std::optional<std::pair<uint32_t, uint32_t>>> offsets;  // reads: each token's span of the state text
    uint32_t width = 0;                                                 // the state rows a read scores
  };
  std::vector<Question> questions;
  std::vector<Sequence> sequences;
  std::vector<Group> groups;
  std::vector<Clip> clips;   // the media clips in order, then the spoken questions' in question order
  std::wstring context;                                       // the state as text: what a span indexes
  std::vector<std::tuple<size_t, size_t, std::string>> paths;  // a JSON state's string values and their paths
  uint32_t input_tokens = 0;
  std::string score_readout = "median";
  std::optional<double> abstain_below;
};

class Decider {
 public:
  // The snapshot's tokenizer.json, tokenizer_config.json (BOS), config.json (d1_codes, d1_numbers, d1_attention,
  // d1_set_size) and calibration.json.
  explicit Decider(const std::string& snapshot);

  // One request: its questions checked (Refused) and its sequences built.
  Plan plan(const nlohmann::ordered_json& request) const;
  // {"answers", "usage"} from each sequence's pass (in plan.sequences' order); `hidden`: the rows' width.
  nlohmann::ordered_json answer(const Plan& plan, const std::vector<Answer>& passes, uint32_t hidden) const;
  uint32_t set_size() const { return set_size_; }
  // One media item decoded and resampled to 16 kHz with its encoder rows (refusals name `what`): a request's clip, or
  // one of the clips POST /v1/d1/slots takes beside its ids.
  Plan::Clip clip(const nlohmann::ordered_json& item, const std::string& what) const;
  uint32_t audio_id() const { return audio_id_; }   // <|audio|>, 0 without an audio encoder

 private:
  Question question(const std::string& name, const nlohmann::ordered_json& q) const;
  std::pair<std::wstring, std::vector<int>> suffix(const Question& q) const;
  std::wstring markup(const Plan::Clip& clip) const;
  std::wstring block(const Question& q) const;
  std::vector<std::pair<std::string, uint32_t>> aliases(const std::vector<std::string>& labels) const;
  std::vector<uint32_t> single_ids(const std::vector<std::string>& texts) const;
  std::wstring plain(std::wstring_view text, std::vector<size_t>* boundaries = nullptr) const;
  double through(const std::string& table, double value) const;

  tok::Tokenizer tok_;
  std::string bos_;
  std::vector<std::wstring> specials_;   // the special added tokens past one character, longest first
  int codes_ = 1;                        // d1_codes: option codes past 26 (1: 00.., 2: AA..)
  bool numbers_ = false;                 // d1_numbers: a grid of integers read on the tokenizer's numbers
  uint32_t set_size_ = 4;                // d1_set_size
  bool audio_ = false;                   // the checkpoint has an audio encoder (config.json's audio_encoder_config)
  uint32_t audio_id_ = 0;                // <|audio|>
  double temperature_ = 1.0;
  std::map<std::string, double> temperatures_;
  std::map<std::string, std::vector<std::pair<double, double>>> tables_;
};

}  // namespace runtime::lfm3
