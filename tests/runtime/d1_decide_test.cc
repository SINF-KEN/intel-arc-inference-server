// d1_decide_test - the host side of b70-serve's decision routes (runtime/lfm3/decide.h) against d1's own host code,
// no card: for d1-2B or d1-Omni-2B, every request of the fixture (tools/oracle/d1_decide_fixture.py: d1's system_one
// over a synthetic backbone, every text question type, packed past the set size, null / string / JSON / special-token
// states, the read_kwargs) planned to the same sequences (ids, state length, each token's question, each slot's row
// and asked ids, the state rows a read scores), answered from the fixture's pass rows to d1's answers (decisions,
// strings, spans and paths exact; probabilities within 2e-5: d1 subtracts the logsumexp in fp32 and dots the pointer
// in fp32, the engine reads both in double) and usage; d1's strict number / date / unit readings on their own
// inputs; and the refusals (picture questions, media, spoken instructions, the limits, d1's own checks).
// For d1-Omni-2B, the audio requests too (clips heading a text or null state, two clips, spoken questions packed in a
// set, a decoded waveform): each clip the fixture names by file (the tones it wrote beside itself) sent as
// input_audio base64, every sequence's <|audio|> runs on d1's clips and rows; and the clip refusals (a picture, a
// path, an unknown format, bad base64, a waveform without its rate or with 9 channels, a clip past 600 s, a request
// past 30 min). For d1-2B, audio of any form is refused.
//
//   d1_decide_test FIXTURE.json SNAPSHOT_DIR   (the snapshot's tokenizer.json, tokenizer_config.json, config.json,
//                                              calibration.json; skips, 77, when absent)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "runtime/lfm3/decide.h"
#include "runtime/lfm3/written.h"

namespace {

using json = nlohmann::ordered_json;
using runtime::lfm3::Decider;

uint16_t bf16_of(double v) {
  const float f = float(v);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  CHECK((u & 0xFFFF) == 0);   // the fixture's rows are bf16 values
  return uint16_t(u >> 16);
}

// `got` against d1's `want`: the same shape, keys in the same order, strings and integers equal, floats within `tol`
// (relative past 1)
bool same(const json& got, const json& want, double tol, const std::string& at) {
  const auto fail = [&] {
    std::fprintf(stderr, "%s: engine %s, d1 %s\n", at.c_str(), got.dump().c_str(), want.dump().c_str());
    return false;
  };
  if (want.is_number() && got.is_number()) {
    if (want.is_number_integer() && got.is_number_integer()) return got == want || fail();
    const double a = got.get<double>(), b = want.get<double>();
    return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)) || fail();
  }
  if (got.type() != want.type()) return fail();
  if (want.is_object()) {
    if (got.size() != want.size()) return fail();
    auto g = got.begin();
    for (auto w = want.begin(); w != want.end(); ++w, ++g)
      if (g.key() != w.key() || !same(*g, *w, tol, at + "." + w.key())) return g.key() == w.key() ? false : fail();
    return true;
  }
  if (want.is_array()) {
    if (got.size() != want.size()) return fail();
    for (size_t i = 0; i < want.size(); ++i)
      if (!same(got[i], want[i], tol, at + "[" + std::to_string(i) + "]")) return false;
    return true;
  }
  return got == want || fail();
}

json request(json body, json state, json questions) {
  body["state"] = std::move(state);
  body["questions"] = std::move(questions);
  return body;
}

std::string base64(const std::vector<uint8_t>& b) {
  static const char* abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < b.size(); i += 3) {
    const uint32_t v = uint32_t(b[i]) << 16 | (i + 1 < b.size() ? uint32_t(b[i + 1]) << 8 : 0) |
                       (i + 2 < b.size() ? b[i + 2] : 0);
    const size_t kept = std::min<size_t>(b.size() - i, 3) + 1;   // characters that carry bits; the rest pad
    for (size_t k = 0; k < 4; ++k) out += k < kept ? abc[(v >> (18 - 6 * k)) & 63] : '=';
  }
  return out;
}

json input_audio(const std::vector<uint8_t>& bytes, const char* format = "wav") {
  return {{"type", "input_audio"}, {"input_audio", {{"data", base64(bytes)}, {"format", format}}}};
}

// The fixture's clips named by file (d1 read them from its folder) as the server takes them: input_audio, base64
json sent(const json& item, const std::string& dir) {
  if (!item.is_object() || !item.contains("path")) return item;
  std::ifstream f(dir + "/" + item["path"].get<std::string>(), std::ios::binary);
  CHECK(f.good());
  return input_audio(std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {}));
}

json sent_request(json req, const std::string& dir) {
  if (req.contains("media"))
    for (json& m : req["media"]) m = sent(m, dir);
  for (auto& [name, q] : req["questions"].items())
    if (q.contains("instructions")) q["instructions"] = sent(q["instructions"], dir);
  return req;
}

// an 8-bit mono WAV of `frames` silent frames at `rate`
std::vector<uint8_t> silent_wav(uint32_t frames, uint32_t rate) {
  std::vector<uint8_t> b;
  const auto put = [&](uint32_t v, int n) {
    for (int i = 0; i < n; ++i) b.push_back(uint8_t(v >> (8 * i)));
  };
  b.insert(b.end(), {'R', 'I', 'F', 'F'});
  put(36 + frames, 4);
  b.insert(b.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
  put(16, 4), put(1, 2), put(1, 2), put(rate, 4), put(rate, 4), put(1, 2), put(8, 2);
  b.insert(b.end(), {'d', 'a', 't', 'a'});
  put(frames, 4);
  b.resize(b.size() + frames, 128);
  return b;
}

void refused(const Decider& d, const json& req, const char* what) {
  try {
    (void)d.plan(req);
  } catch (const runtime::lfm3::Refused& e) {
    std::printf("  refused (%s): %s\n", what, e.what());
    return;
  }
  std::fprintf(stderr, "not refused: %s\n", what);
  std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: d1_decide_test FIXTURE.json SNAPSHOT_DIR\n");
    return 2;
  }
  const std::string snapshot = argv[2];
  for (const char* f : {"tokenizer.json", "tokenizer_config.json", "config.json", "calibration.json"})
    if (!std::filesystem::exists(snapshot + "/" + f)) {
      std::printf("SKIP: %s/%s not found (the d1 snapshot's small files)\n", snapshot.c_str(), f);
      return 77;
    }
  std::ifstream in(argv[1]);
  const json fixture = json::parse(in);
  const std::string dir = std::filesystem::path(argv[1]).parent_path().string();
  const Decider decider(snapshot);
  std::ifstream config_file(snapshot + "/config.json");
  const bool audio = json::parse(config_file).contains("audio_encoder_config");
  const uint32_t hidden = fixture.at("hidden").get<uint32_t>();
  size_t sequences = 0, slots = 0;
  for (const json& c : fixture.at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    const runtime::lfm3::Plan plan = decider.plan(sent_request(c.at("request"), dir));
    const json& want = c.at("sequences");
    CHECK_EQ(plan.sequences.size(), want.size());
    std::vector<runtime::lfm3::Answer> passes;
    for (size_t s = 0; s < want.size(); ++s) {
      const runtime::lfm3::Sequence& seq = plan.sequences[s];
      const runtime::lfm3::Plan::Group& g = plan.groups[s];
      const json& w = want[s];
      const auto ids = w.at("ids").get<std::vector<uint32_t>>();
      if (seq.ids != ids) {
        size_t i = 0;
        while (i < std::min(ids.size(), seq.ids.size()) && ids[i] == seq.ids[i]) ++i;
        std::fprintf(stderr, "%s: sequence %zu's ids differ from d1's at token %zu of %zu (d1 %zu)\n", name.c_str(), s,
                     i, seq.ids.size(), ids.size());
        for (size_t k = i; k < std::min(seq.ids.size(), i + 6); ++k) std::fprintf(stderr, " %u", seq.ids[k]);
        return 1;
      }
      CHECK_EQ(seq.state_len, w.at("state_len").get<uint32_t>());
      CHECK(seq.question == w.at("question").get<std::vector<int32_t>>());
      CHECK_EQ(g.slots.size(), w.at("slots").size());
      CHECK_EQ(g.width, w.contains("state_rows") ? uint32_t(w["state_rows"].size()) : 0u);
      CHECK_EQ(seq.state_rows, g.width);
      const json clips = w.contains("clips") ? w["clips"] : json::array();   // [clip, first row, rows] a run
      CHECK_EQ(g.runs.size(), clips.size());
      for (size_t r = 0; r < clips.size(); ++r) {
        CHECK_EQ(g.runs[r].clip, clips[r][0].get<uint32_t>());
        CHECK_EQ(g.runs[r].row, clips[r][1].get<uint32_t>());
        CHECK_EQ(plan.clips[g.runs[r].clip].rows, clips[r][2].get<uint32_t>());
      }
      runtime::lfm3::Answer a;
      for (size_t j = 0; j < g.slots.size(); ++j) {   // d1's slot order is the plan's: question, then its slot
        const runtime::lfm3::Plan::Slot& sl = g.slots[j];
        const json& ws = w["slots"][j];
        CHECK(plan.questions[sl.question].name == ws.at("question").get<std::string>());
        CHECK_EQ(sl.index, ws.at("slot").get<uint32_t>());
        CHECK_EQ(sl.row, ws.at("row").get<uint32_t>());
        CHECK_EQ(sl.read, ws.contains("query"));
        if (sl.read) {
          for (const json& v : ws["query"]) a.slot_hidden.push_back(bf16_of(v.get<double>()));
        } else {
          CHECK(plan.questions[sl.question].asked == ws.at("ids").get<std::vector<uint32_t>>());
          for (const json& v : ws["logits"]) a.logits.push_back(bf16_of(v.get<double>()));
        }
        ++slots;
      }
      if (w.contains("state_rows"))
        for (const json& row : w["state_rows"])
          for (const json& v : row) a.state_hidden.push_back(bf16_of(v.get<double>()));
      passes.push_back(std::move(a));
      ++sequences;
    }
    const json got = decider.answer(plan, passes, hidden);
    if (!same(got["answers"], c.at("answers"), 2e-5, name) || !same(got["usage"], c.at("usage"), 0, name + ".usage"))
      return 1;
    std::printf("  %-16s %zu sequences, %u tokens: the same ids, slots and answers\n", name.c_str(),
                plan.sequences.size(), plan.input_tokens);
  }
  size_t readings = 0;
  for (const json& r : fixture.at("readings")) {
    const std::string kind = r.at("kind").get<std::string>();
    const std::wstring text = runtime::lfm3::widen(r.at("text").get<std::string>()),
                       context = runtime::lfm3::widen(r.at("context").get<std::string>());
    json got;
    if (kind == "number") {
      got = runtime::lfm3::parse_number(text, context, r["unit"].is_string()
                                                          ? std::optional(runtime::lfm3::widen(r["unit"].get<std::string>()))
                                                          : std::nullopt);
    } else if (kind == "date") {
      const auto [value, ambiguous] = runtime::lfm3::parse_date(text, context);
      got = json::array({value ? json(*value) : json(nullptr), ambiguous});
    } else {
      const auto unit = runtime::lfm3::written_unit(text);
      got = unit ? json(runtime::lfm3::narrow(*unit)) : json(nullptr);
    }
    // an integer past int64 (d1's Python int) is read as a float here: equal as a number
    if (!same(got, r.at("result"), 1e-15, kind + " " + r["text"].dump() + " in " + r["context"].dump())) return 1;
    ++readings;
  }
  std::printf("%s: %zu requests, %zu sequences, %zu slots, %zu readings equal to d1's\n",
              fixture.at("model").get<std::string>().c_str(), fixture.at("cases").size(), sequences, slots, readings);

  const json noul = {{"type", "noul"}, {"instructions", "Is it urgent?"}};
  const json base = json::object();
  refused(decider, json::array(), "a list body here");
  refused(decider, {{"questions", {{"a", noul}}}}, "no state");
  refused(decider, request(base, "x", json::array()), "questions not an object");
  refused(decider, request(base, "x", {{"a", {{"type", "box"}, {"instructions", "Where is the cup?"}}}}), "box");
  refused(decider, request(base, "x", {{"a", {{"type", "boxes"}, {"instructions", "Every cup."}}}}), "boxes");
  refused(decider, request({{"media", {{{"type", "image"}, {"path", "a.png"}}}}}, nullptr, {{"a", noul}}), "a picture");
  refused(decider, request(base, "x", {{"a", {{"type", "noul"}, {"instructions", {{"type", "audio"}, {"path", "q.wav"}}}}}}),
          "spoken instructions by path");
  const json tone = input_audio(silent_wav(1600, 16000));
  const auto with_media = [&](const json& item) {
    return request({{"media", json::array({item})}}, nullptr, {{"a", noul}});
  };
  if (!audio) {
    refused(decider, with_media(tone), "audio on a checkpoint without an audio encoder");
    refused(decider, request(base, "x", {{"a", {{"type", "noul"}, {"instructions", tone}}}}), "spoken, no audio encoder");
  } else {
    CHECK_EQ(decider.plan(with_media(tone)).clips.at(0).rows, 2u);   // 1,600 samples: padded to 1,680, 9 frames
    refused(decider, with_media({{"type", "audio"}, {"path", "a.wav"}}), "a clip path");
    refused(decider, with_media(input_audio(silent_wav(1600, 16000), "ogg")), "an unknown format");
    refused(decider, with_media({{"type", "input_audio"}, {"input_audio", {{"data", "UklG*"}, {"format", "wav"}}}}),
            "bad base64");
    refused(decider, with_media({{"type", "audio"}, {"audio", {0.1, 0.2}}}), "a waveform without its rate");
    json nine = json::array();
    for (int c = 0; c < 9; ++c) nine.push_back(json::array({0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}));
    refused(decider, with_media({{"type", "audio"}, {"audio", nine}, {"sampling_rate", 16000}}), "9 channels");
    refused(decider, with_media(input_audio(silent_wav(600 * 8000 + 1, 8000))), "a clip past 600 s");
    const json long_clip = input_audio(silent_wav(500 * 8000, 8000));
    refused(decider, request({{"media", json::array({long_clip, long_clip, long_clip, long_clip})}}, nullptr,
                             {{"a", noul}}), "a request past 30 min");
  }
  refused(decider, request(base, "x", {{"a", {{"instructions", "Is it?"}}}}), "no type");
  refused(decider, request(base, "x", {{"a", {{"type", "noul"}, {"instructions", "  "}}}}), "blank instructions");
  refused(decider, request(base, "x", {{"a", {{"type", "choice"}, {"instructions", "Which?"}}}}), "choice without criteria");
  refused(decider, request(base, "x", {{"a", {{"type", "choice"}, {"instructions", "Which?"},
                                              {"criteria", {"low", "high"}}}}}), "choice with a list");
  json levels = json::array();
  for (int i = 0; i < 11; ++i) levels.push_back(std::to_string(i));
  refused(decider, request(base, "x", {{"a", {{"type", "score"}, {"instructions", "How?"}, {"criteria", levels}}}}),
          "11 levels");
  refused(decider, request(base, "x", {{"a", {{"type", "noul"}, {"instructions", "Is it?"}, {"multiple", true}}}}),
          "multiple on a noul");
  refused(decider, request(base, "x", {{"a", {{"type", "number"}, {"instructions", "How many?"}, {"step", 1}}}}),
          "step without range");
  refused(decider, request(base, "x", {{"a", {{"type", "text"}, {"instructions", "Which?"}, {"range", {0, 1}}}}}),
          "range on a text read");
  refused(decider, request(base, "x", {{"a", {{"type", "number"}, {"instructions", "How many?"}, {"range", {0, 1}},
                                              {"step", 0.3}}}}), "a step that does not divide the range");
  refused(decider, request(base, "x", {{"a", {{"type", "number"}, {"instructions", "How many?"}, {"range", {5, 1}}}}}),
          "a range high to low");
  refused(decider, request(base, "x", {{"a", {{"type", "number"}, {"instructions", "How much?"}, {"unit", 5}}}}),
          "a unit that is no string");
  json many = json::object(), options = json::object();
  for (size_t i = 0; i <= runtime::lfm3::kMaxQuestions; ++i) many["q" + std::to_string(i)] = noul;
  refused(decider, request(base, "x", many), "513 questions");
  for (size_t i = 0; i <= runtime::lfm3::kMaxOptions; ++i) options["o" + std::to_string(i)] = nullptr;
  refused(decider, request(base, "x", {{"a", {{"type", "choice"}, {"instructions", "Which?"}, {"criteria", options}}}}),
          "257 options");
  std::string long_state;
  for (int i = 0; i < 70000; ++i) long_state += "word ";
  refused(decider, request(base, long_state, {{"a", noul}}), "a sequence past the pass's rows");
  refused(decider, request({{"read_kwargs", {{"decision_attention_layout", "state_sees_no_questions"}}}}, "x",
                           {{"a", noul}}), "an unknown read_kwargs");
  refused(decider, request({{"read_kwargs", {{"set_size", 0}}}}, "x", {{"a", noul}}), "set_size 0");
  refused(decider, request({{"read_kwargs", {{"set_size", true}}}}, "x", {{"a", noul}}), "set_size true");
  refused(decider, request({{"read_kwargs", {{"score_readout", "mode"}}}}, "x", {{"a", noul}}), "score_readout mode");
  refused(decider, request({{"read_kwargs", {{"abstain_below", 0}}}}, "x", {{"a", noul}}), "abstain_below 0");
  std::printf("PASS\n");
  return 0;
}
