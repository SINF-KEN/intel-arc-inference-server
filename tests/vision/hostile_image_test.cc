// Hostile image files (tests/vision/hostile, from tools/oracle/hostile_image_corpus.py): truncated and lying headers,
// huge dimensions, a deflate bomb, CMYK, 16-bit, palette, animated GIF and WebP. Each one decodes, or is refused with
// std::invalid_argument (the request's 400) holding the phrase cases.json names; none crashes. The large pictures of
// every decode path (`peak`) are decoded, and decoded and preprocessed under the fixtures' processor config, the heap
// they hold at its peak (counted by the test's own malloc and free) read against what the server charges for them
// (ImageInfo::peak_bytes, preprocess_peak_bytes): never under it, and not more than a third over. Host only (glibc).
// Without libwebp7 (vision::webp_available false: hostile_image_test_no_webp, `no-webp`), every WebP file is refused
// with a 400 that names libwebp7 and every other file is as cases.json says.
//   hostile_image_test <tests/vision/hostile> <tests/vision/fixtures> [no-webp]
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <malloc.h>

#include "check.h"
#include "common/json.h"
#include "vision/image.h"

namespace {

std::string g_dir;

// The heap the process holds, counted by its own malloc, free, realloc and calloc (which forward to glibc's): every
// decoder's buffers (stb_image's, libwebp's, the vectors') come from them.
std::atomic<int64_t> g_live{0}, g_peak{0};

void counted(void* p, int sign) {
  if (p == nullptr) return;
  const int64_t now = g_live += sign * int64_t(malloc_usable_size(p));
  for (int64_t peak = g_peak; now > peak && !g_peak.compare_exchange_weak(peak, now);) {}
}

// The heap fn adds at its peak.
uint64_t peak_heap(const std::function<void()>& fn) {
  const int64_t before = g_live;
  g_peak = before;
  fn();
  return uint64_t(g_peak - before);
}

// the charge is never under the measured peak, and not more than a third (and the small buffers) over it
bool charged_right(const std::string& what, uint64_t charged, uint64_t measured, uint64_t pixels) {
  const uint64_t slack = 1ull << 20;   // the threads' and the tables' small buffers
  std::printf("  %-34s %5.2f bytes a pixel charged, %5.2f measured\n", what.c_str(), double(charged) / pixels,
              double(measured) / pixels);
  return measured <= charged && charged <= measured + measured / 3 + slack;
}

std::vector<uint8_t> read_file(const std::string& name) {
  std::ifstream in(g_dir + "/" + name, std::ios::binary);
  CHECK(in.good());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

// "" when fn decodes, else what it was refused with; anything but std::invalid_argument fails the test
template <class Fn>
std::string refusal(Fn fn) {
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void __libc_free(void*);

void* malloc(size_t n) {
  void* p = __libc_malloc(n);
  counted(p, 1);
  return p;
}
void* calloc(size_t n, size_t size) {
  void* p = __libc_calloc(n, size);
  counted(p, 1);
  return p;
}
void* realloc(void* old, size_t n) {
  const int64_t was = old ? int64_t(malloc_usable_size(old)) : 0;
  void* p = __libc_realloc(old, n);
  if (p != nullptr || n == 0) g_live -= was;
  counted(p, 1);
  return p;
}
void free(void* p) {
  counted(p, -1);
  __libc_free(p);
}
}

int main(int argc, char** argv) {
  CHECK(argc == 3 || (argc == 4 && std::strcmp(argv[3], "no-webp") == 0));
  g_dir = argv[1];
  const bool webp = vision::webp_available();
  if (!webp && argc == 3) {
    std::printf("SKIP: libwebp7 (libwebp.so.7) is not installed; the WebP cases need it\n");
    return 77;
  }
  CHECK(webp == (argc == 3));
  const vision::ProcessorConfig cfg = vision::processor_config(argv[2]);
  std::ifstream in(g_dir + "/cases.json");
  CHECK(in.good());
  const common::json::Value doc = common::json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
  int decoded = 0, refused = 0;
  for (const common::json::Value& c : doc.at("cases").arr()) {
    const std::string file = c.at("file").str();
    const std::string expect = webp || !file.ends_with(".webp") ? c.at("expect").str() : "libwebp7";
    const std::vector<uint8_t> bytes = read_file(file);
    const std::string why = refusal([&] {
      const vision::ImageInfo info = vision::probe_image(bytes);
      const vision::Image im = vision::decode_image(bytes);
      CHECK(im.width == info.width && im.height == info.height);
      CHECK(im.rgb.size() == size_t(im.width) * im.height * 3);
      const vision::Picture p = vision::decode_picture(bytes);
      CHECK(p.image.width == im.width && p.image.height == im.height);
    });
    if (expect == "ok") {
      if (!why.empty()) {
        std::fprintf(stderr, "%s: refused (%s), expected to decode\n", file.c_str(), why.c_str());
        return 1;
      }
      ++decoded;
    } else {
      if (why.find(expect) == std::string::npos) {
        std::fprintf(stderr, "%s: %s, expected a refusal holding \"%s\"\n", file.c_str(),
                     why.empty() ? "decoded" : ("refused (" + why + ")").c_str(), expect.c_str());
        return 1;
      }
      ++refused;
    }
  }
  std::printf("hostile files: %d decoded, %d refused as stated, none crashed\n", decoded, refused);

  int peaks = 0;
  bool all_right = true;
  for (const common::json::Value& c : doc.at("cases").arr()) {
    const std::string file = c.at("file").str();
    if (!c.find("peak") || (!webp && file.ends_with(".webp"))) continue;
    const std::vector<uint8_t> bytes = read_file(file);
    const vision::ImageInfo info = vision::probe_image(bytes);
    const uint64_t pixels = uint64_t(info.width) * info.height;
    const uint64_t decode = peak_heap([&] { (void)vision::decode_image(bytes); });
    const uint64_t both = peak_heap([&] { (void)vision::preprocess(vision::decode_image(bytes), cfg); });
    const uint64_t pre = vision::preprocess_peak_bytes(info.height, info.width, cfg);
    all_right = charged_right(file + " decode", info.peak_bytes, decode, pixels) && all_right;
    all_right = charged_right(file + " + preprocess", std::max(info.peak_bytes, pre), both, pixels) && all_right;
    ++peaks;
  }
  CHECK(all_right);
  std::printf("peak memory: %d pictures, every decode path's peak within its charge\n", peaks);
  std::printf("hostile_image_test: ok\n");
  return 0;
}
