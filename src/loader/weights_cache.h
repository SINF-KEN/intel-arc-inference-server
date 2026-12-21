#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// --weights-cache DIR: the repacked weights of a load kept on disk, so a later load of the same checkpoint in the same
// layout reads them instead of repacking (and, under tp, cutting) every layer again. Opt-in: nothing is written
// without the flag.
//
// An entry is a folder `<DIR>/<name>-<16 hex digits>`: `key.txt` (every input that decides the bytes, as text - the
// hex digits are its hash), one file a piece (`<piece>.bin`, e.g. one layer's half for one card) and `complete`,
// written last. `<name>` is the caller's name and the checkpoint's (the hub repo `org--name` of a snapshot in the
// Hugging Face cache, else the snapshot folder's own name). A load whose key has a complete entry with the same key.txt
// reads it; anything else - no folder, no `complete`, another key.txt - loads as without the cache and writes the
// entry, after removing the entries of the same `<name>` (one entry a checkpoint and layout on the disk: two exports
// of one model, e.g. its int4 and int3 experts, keep one each).
//
// The key: the format version, the repacked bytes' version (`source`: the caller's, bumped by hand in the change that
// alters the bytes - a source hash keyed a new entry on every edit, ~67 GB rewritten on an upgrade's first load), the
// checkpoint's files (name, size, modification time) and the caller's layout text (the form, the split, the layers).
namespace loader {

class WeightsCache {
 public:
  // `dir` empty: off. `snapshot`: the resolved snapshot folder whose files the key names. `layout`: the caller's text.
  WeightsCache(const std::string& dir, const std::string& name, const std::string& snapshot, const std::string& layout,
               const std::string& source);

  bool on() const { return !dir_.empty(); }
  bool hit() const { return hit_; }   // a complete entry with this key: read the pieces
  const std::string& path() const { return path_; }

  // A miss: the pieces are written as they come (each `<piece>.bin.tmp`, then renamed), then finish() writes
  // `complete`. A piece's writer and reader stream its fields in order.
  class Writer {
   public:
    Writer(const WeightsCache& c, const std::string& piece);
    ~Writer();
    void put(const void* p, size_t n);
    template <class T>
    void pod(const T& v) {
      put(&v, sizeof v);
    }
    template <class T>
    void vec(const std::vector<T>& v) {
      const uint64_t n = v.size();
      put(&n, 8);
      put(v.data(), n * sizeof(T));
    }
    void close();   // flushed and renamed into place

   private:
    FILE* f_ = nullptr;
    std::string tmp_, path_;
  };
  class Reader {
   public:
    Reader(const WeightsCache& c, const std::string& piece);
    ~Reader();
    void get(void* p, size_t n);
    template <class T>
    void pod(T& v) {
      get(&v, sizeof v);
    }
    template <class T>
    void vec(std::vector<T>& v) {
      uint64_t n = 0;
      get(&n, 8);
      v.resize(n);
      get(v.data(), n * sizeof(T));
    }
    void close();   // throws unless the whole file was read

   private:
    FILE* f_ = nullptr;
    std::string path_;
  };
  void finish() const;

 private:
  std::string dir_, name_, key_, path_;
  bool hit_ = false;
};

}  // namespace loader
