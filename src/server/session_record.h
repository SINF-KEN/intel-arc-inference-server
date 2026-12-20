#pragma once
// The --session-record recorder: each finished request's new token ids (the prompt from the cut below plus the
// output) appended to one file per server run under the user's cache directory, keyed by the vocabulary. Nothing
// else is kept and nothing leaves the machine. Pure host code; unit-tested by tests/server/session_record_test.cc.
//
// The directory ${XDG_CACHE_HOME:-~/.cache}/b70/session-lookup/<vocab id>/ is created 0700, its files 0600, and
// holds: README (written once), recordings/ (one <yyyymmdd-hhmmss>-<pid>.ids file per server run), trees (the
// work trees named by b70-lookup add-tree), store.ngs (built by session_store_build), lock (held shared by every
// server using the directory, exclusive by a build and by forget). The directory id is the first 16 hex digits
// of the sha256 of the vocabulary (tokenizer.json's model.vocab plus added_tokens, sorted keys) - one store per
// vocabulary, shared by every model with the same ids.
//
// A recording file is a 4 KiB header (magic "B70REC01", version, the vocab id, the start day, the model's name)
// and then one record a finished request: u32 n_prompt_new, u32 n_out, u32 day (days since 1970), the ids - one
// write per record. A request the client hung up on is recorded with the ids it generated.
//
// The cut: n_prompt_new is the prompt from its longest common prefix with the last 8 recorded requests (their
// prompt and output, kept in RAM), less 64 ids of context, so a match can still start before the cut.
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace server {

// The shared lock held by a server that records or drafts from a vocabulary's directory.
class SessionDirectory {
 public:
  explicit SessionDirectory(const std::string& vocab, const char* flag);
  ~SessionDirectory();
  SessionDirectory(const SessionDirectory&) = delete("holds an open file and its lock; pass it by reference");
  SessionDirectory& operator=(const SessionDirectory&) = delete("holds an open file and its lock; pass it by reference");

  const std::string& dir() const { return dir_; }

 private:
  std::string dir_;
  int fd_;
};

class SessionRecord {
 public:
  static constexpr uint32_t kKeepRequests = 8;    // the cut's window (prompt + output kept in RAM)
  static constexpr uint32_t kContextIds = 64;     // the ids kept before the cut
  static constexpr uint32_t kHeaderBytes = 4096;

  // The store directory's id: the first 16 hex digits of the sha256 of the vocabulary (model.vocab plus
  // added_tokens of tokenizer.json, tokens in sorted order, each u32 length + UTF-8 bytes + u32 id; added tokens
  // also a u8 special flag, sorted by id).
  static std::string vocab_id(const std::string& tokenizer_json_path);
  // ${XDG_CACHE_HOME:-~/.cache}/b70/session-lookup/<vocab id>/
  static std::string store_dir(const std::string& vocab_id);

  // Creates the directory (0700), recordings/, the README (once), takes the shared lock and opens this run's
  // recording file with its header. Throws std::runtime_error (the path, the error, what to do) when the
  // directory cannot be used.
  SessionRecord(std::string vocab_id, std::string model_name);
  ~SessionRecord();
  SessionRecord(const SessionRecord&) = delete("holds an open file and its lock; pass it by reference");
  SessionRecord& operator=(const SessionRecord&) = delete("holds an open file and its lock; pass it by reference");

  const std::string& dir() const { return directory_.dir(); }
  // Appends one record, one write; safe from several request threads (one mutex).
  void record(const std::vector<uint32_t>& prompt_ids, const std::vector<uint32_t>& out_ids);
  size_t sessions() const;             // the recording files in the directory (this run's included)
  uint64_t recording_bytes() const;    // their total size

 private:
  SessionDirectory directory_;
  int fd_ = -1;
  std::mutex mutex_;
  std::deque<std::vector<uint32_t>> history_;   // the last kKeepRequests requests' prompt + output
};

}  // namespace server
