// Host-side image input for Inkling 2 Mini's vision tower (src/vision/inkling_image.h) against transformers 5.26's
// Inkling2ImageProcessor, from the fixtures tools/oracle/inkling2_image_fixtures.py wrote: the tile grid, every fixture
// decoded and preprocessed bit-exact (JPEG pixels, which stb_image decodes within a few levels of libjpeg-turbo, are
// checked from PIL's pixels and from our own within a stated tolerance), the digest, the processor_config.json
// refusals and the token limit. Host only.
//   inkling_image_test <tests/vision/inkling_fixtures> <tests/vision/fixtures>
// The second directory holds the encoded inputs most cases name and PIL's pixels of the JPEG ones
// (qwen4_image_fixtures.py).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <string>

#include "check.h"
#include "common/bf16.h"
#include "common/json.h"
#include "server/sha256.h"
#include "vision/inkling_image.h"

namespace {

std::string g_dir, g_qwen;

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.good());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}
std::string read_text(const std::string& path) {
  const auto b = read_file(path);
  return std::string(b.begin(), b.end());
}
std::string hex(const uint8_t* p, size_t n) {
  std::string s;
  char b[3];
  for (size_t i = 0; i < n; ++i) {
    std::snprintf(b, sizeof b, "%02x", p[i]);
    s += b;
  }
  return s;
}
std::string sha_hex(const void* data, size_t len) {
  const auto d = server::sha256(data, len);
  return hex(d.data(), d.size());
}

// The body of std::invalid_argument thrown by fn, or "" when it did not throw (anything else fails the test).
std::string refusal(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}
void expect_refusal(const std::function<void()>& fn, const char* mentions) {
  const std::string what = refusal(fn);
  if (what.find(mentions) == std::string::npos) {
    std::fprintf(stderr, "expected a refusal mentioning \"%s\", got \"%s\"\n", mentions, what.c_str());
    std::exit(1);
  }
}

constexpr uint32_t kPatch = 20, kMaxTokens = 1u << 20;

// ---------------------------------------------------------------- processor_config

void processor_config_cases() {
  const auto cfg = vision::inkling_processor_config(g_dir);
  CHECK(cfg.tile == 40 && cfg.image_token == "<|unused_200054|>");
  for (int c = 0; c < 3; ++c) CHECK(cfg.mean[c] == 0.5f && cfg.std[c] == 0.5f);

  const auto dir = std::filesystem::temp_directory_path() / "b70_inkling_image_test_config";
  std::filesystem::create_directories(dir);
  const std::string good = read_text(g_dir + "/processor_config.json");
  auto expect_error = [&](const std::string& text, const char* mentions) {
    std::ofstream(dir / "processor_config.json", std::ios::binary) << text;
    try {
      vision::inkling_processor_config(dir.string());
    } catch (const std::runtime_error& e) {
      CHECK(std::string(e.what()).find(mentions) != std::string::npos);
      return;
    }
    std::fprintf(stderr, "inkling_processor_config accepted a config with a bad %s\n", mentions);
    std::exit(1);
  };
  auto replaced = [&](const std::string& from, const std::string& to) {
    std::string t = good;
    const size_t at = t.find(from);
    CHECK(at != std::string::npos);
    return t.replace(at, from.size(), to);
  };
  std::filesystem::remove(dir / "processor_config.json");
  try {
    vision::inkling_processor_config(dir.string());
    CHECK(false);
  } catch (const std::runtime_error& e) {
    CHECK(std::string(e.what()).find("processor_config.json") != std::string::npos);
  }
  expect_error(replaced("Inkling2ImageProcessor", "Qwen2VLImageProcessor"), "image_processor_type");
  expect_error(replaced("\"image_token\"", "\"image_tokens\""), "image_token");
  expect_error(replaced("\"width\": 40", "\"width\": 20"), "square");
  expect_error(replaced("\"height\": 40", "\"height\": 0"), "size.height");
  expect_error(replaced("\"image_std\": [\n      0.5,", "\"image_std\": [\n      0.0,"), "image_std");
  expect_error(replaced("\"do_normalize\": true", "\"do_normalize\": false"), "do_normalize");
  expect_error(replaced("0.00392156862745098", "0.5"), "rescale_factor");
  std::filesystem::remove_all(dir);
  std::printf("processor_config: read, and refused when it names another processor or turns a step off\n");
}

// ---------------------------------------------------------------- the tile grid

void grid_cases() {
  const auto cfg = vision::inkling_processor_config(g_dir);
  auto grid = [&](uint32_t h, uint32_t w) { return vision::inkling_grid(h, w, cfg, kMaxTokens); };
  CHECK(grid(1080, 1920).rows == 27 && grid(1080, 1920).cols == 48 && grid(1080, 1920).tokens() == 1296);
  CHECK(grid(1, 1).tokens() == 1);
  CHECK(grid(40, 40).tokens() == 1 && grid(41, 40).rows == 2 && grid(40, 41).cols == 2);
  CHECK(grid(2160, 3840).tokens() == 54 * 96);
  expect_refusal([&] { grid(0, 5); }, "no pixels");
  expect_refusal([&] { grid(5, 0); }, "no pixels");
  CHECK(vision::inkling_grid(79, 120, cfg, 6).tokens() == 6);
  expect_refusal([&] { vision::inkling_grid(79, 120, cfg, 5); }, "6 image tokens");
  std::printf("tile grid: 1,920 x 1,080 is 27 x 48 = 1,296 tokens\n");

  // A 12 KB PNG whose header claims 10,000 x 10,000 pixels (100 MP, within the decoder's limits): the probe reads its
  // size and the grid refuses its 62,500 tokens over --vision-max-pixels 4,194,304's 2,621 from the header alone. Its
  // pixel data is no deflate stream, so a decode would allocate the 300 MB picture and then fail on it.
  std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 'I', 'H', 'D', 'R',
                              0, 0, 0x27, 0x10, 0, 0, 0x27, 0x10, 8, 2, 0, 0, 0, 0, 0, 0, 0,
                              0, 0, 0x2f, 0xd0, 'I', 'D', 'A', 'T'};   // 12,240 bytes of zeros follow
  png.resize(png.size() + 12240 + 4);
  for (uint8_t v : std::initializer_list<uint8_t>{0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82})
    png.push_back(v);
  CHECK(png.size() > 12000 && png.size() < 12400);
  const vision::ImageInfo info = vision::probe_image(png);
  CHECK(info.width == 10000 && info.height == 10000);
  expect_refusal([&] { vision::inkling_grid(info.height, info.width, cfg, 4194304 / (40 * 40)); },
                 "10000 x 10000 pixels: 250 x 250 = 62500 image tokens (40 x 40 pixels each), over the limit of 2621");
  expect_refusal([&] { vision::decode_picture(png); }, "PNG image cannot be decoded");
  std::printf("a 12 KB PNG claiming 10,000 x 10,000: refused from its header (62,500 tokens over 2,621)\n");
}

// ---------------------------------------------------------------- fixtures

struct Tally {
  int images = 0, exact = 0, jpeg = 0, keyed = 0, arrays = 0, jpeg_decode_max = 0;
  float jpeg_patch_max = 0;
};

void check_patches(const std::string& name, const vision::Patches& got, const common::json::Value& entry) {
  const auto& grid = entry.at("grid_thw").arr();
  CHECK(got.grid_t == grid[0].num() && got.grid_h == grid[1].num() && got.grid_w == grid[2].num());
  CHECK(got.tokens(1) == entry.at("tokens").num());
  CHECK(got.bf16.size() == size_t(got.grid_t) * got.grid_h * got.grid_w * 4800);
  if (const auto* f = entry.find("bf16_file")) {
    const auto want = read_file(g_dir + "/" + f->str());
    CHECK(want.size() == got.bf16.size() * 2);
    for (size_t i = 0; i < got.bf16.size(); ++i)
      if (uint16_t(want[2 * i] | want[2 * i + 1] << 8) != got.bf16[i]) {
        std::fprintf(stderr, "%s: token %zu value %zu is %04x, transformers gives %04x\n", name.c_str(), i / 4800,
                     i % 4800, got.bf16[i], want[2 * i] | want[2 * i + 1] << 8);
        std::exit(1);
      }
  }
  if (sha_hex(got.bf16.data(), got.bf16.size() * 2) != entry.at("bf16_sha256").str()) {
    std::fprintf(stderr, "%s: the bf16 patches differ from transformers'\n", name.c_str());
    std::exit(1);
  }
  CHECK(hex(got.digest.data(), 32) == entry.at("digest").str());
}

void fixture_cases(Tally& t) {
  const auto cfg = vision::inkling_processor_config(g_dir);
  const auto cases = common::json::parse(read_text(g_dir + "/cases.json"));
  for (const auto& entry : cases.at("cases").arr()) {
    const std::string name = entry.at("name").str();
    const std::string dir = entry.at("dir").str() == "qwen" ? g_qwen : g_dir;
    const auto bytes = read_file(dir + "/" + entry.at("file").str());
    const bool is_jpeg = entry.at("format").str() == "jpeg";
    ++t.images;

    const vision::Picture pic = vision::decode_picture(bytes);
    const vision::Image& im = pic.image;
    CHECK(im.width == entry.at("width").num() && im.height == entry.at("height").num());
    CHECK(im.rgb.size() == size_t(im.width) * im.height * 3);
    // the header alone gives the decoded size and, through inkling_grid, transformers' grid
    const vision::ImageInfo info = vision::probe_image(bytes);
    CHECK(info.width == im.width && info.height == im.height);
    const vision::InklingGrid g = vision::inkling_grid(info.height, info.width, cfg, kMaxTokens);
    const auto& grid = entry.at("grid_thw").arr();
    CHECK(grid[0].num() == 1 && g.rows == grid[1].num() && g.cols == grid[2].num());
    // the transparency key: PIL's info["transparency"] after convert("RGB"), as the low byte of each channel
    const common::json::Value& key = entry.at("key");
    if (key.is_array()) {
      CHECK(pic.key.has_value());
      for (size_t c = 0; c < 3; ++c) CHECK((*pic.key)[c] == uint8_t(key.arr()[c].num()));
      ++t.keyed;
    } else {
      CHECK(!pic.key.has_value());
    }
    if (entry.find("bf16_file") != nullptr) ++t.arrays;

    if (!is_jpeg) {
      // PNG, WebP, GIF and BMP decode to PIL's bytes exactly
      if (sha_hex(im.rgb.data(), im.rgb.size()) != entry.at("rgb_sha256").str()) {
        std::fprintf(stderr, "%s: decoded RGB differs from PIL's\n", name.c_str());
        std::exit(1);
      }
      ++t.exact;
      check_patches(name, vision::preprocess_inkling(pic, cfg, kPatch, kMaxTokens), entry);
      continue;
    }
    // JPEG: the preprocess is bit-exact on PIL's decoded pixels; the engine's own decode is within a few levels of them
    ++t.jpeg;
    const auto pil = read_file(g_qwen + "/" + entry.at("rgb_file").str());
    CHECK(pil.size() == im.rgb.size());
    CHECK(sha_hex(pil.data(), pil.size()) == entry.at("rgb_sha256").str());
    const vision::Picture from_pil{
        vision::Image{im.width, im.height, std::vector<uint8_t>(pil.begin(), pil.end())}, {}};
    check_patches(name, vision::preprocess_inkling(from_pil, cfg, kPatch, kMaxTokens), entry);
    int worst = 0;
    for (size_t i = 0; i < pil.size(); ++i) worst = std::max(worst, std::abs(int(pil[i]) - int(im.rgb[i])));
    t.jpeg_decode_max = std::max(t.jpeg_decode_max, worst);
    CHECK(worst <= 3);
    const auto mine = vision::preprocess_inkling(pic, cfg, kPatch, kMaxTokens);
    const auto ref = vision::preprocess_inkling(from_pil, cfg, kPatch, kMaxTokens);
    CHECK(mine.bf16.size() == ref.bf16.size());
    float patch_max = 0;
    for (size_t i = 0; i < ref.bf16.size(); ++i)
      patch_max = std::max(patch_max, std::abs(common::bf16_to_f32(mine.bf16[i]) - common::bf16_to_f32(ref.bf16[i])));
    t.jpeg_patch_max = std::max(t.jpeg_patch_max, patch_max);
    CHECK(patch_max <= 0.04f);
  }
}

// ---------------------------------------------------------------- token limit, digest, layout

void picture_cases() {
  const auto cfg = vision::inkling_processor_config(g_dir);
  auto flat = [](uint32_t w, uint32_t h, uint8_t v) {
    return vision::Picture{vision::Image{w, h, std::vector<uint8_t>(size_t(w) * h * 3, v)}, {}};
  };
  // the limit is on rows * cols, and is refused before the picture's patches are allocated
  CHECK(vision::preprocess_inkling(flat(120, 79, 5), cfg, kPatch, 6).tokens(1) == 6);
  expect_refusal([&] { vision::preprocess_inkling(flat(120, 79, 5), cfg, kPatch, 5); }, "6 image tokens");
  expect_refusal([&] { vision::preprocess_inkling(flat(120, 79, 5), cfg, kPatch, 5); }, "--vision-max-pixels");
  expect_refusal([&] { vision::preprocess_inkling(flat(40, 40, 5), cfg, 7, kMaxTokens); }, "patch");
  std::printf("token limit: refused past max_tokens, before anything is allocated\n");

  const auto p1 = vision::preprocess_inkling(flat(64, 64, 128), cfg, kPatch, kMaxTokens);
  CHECK(p1.grid_t == 1 && p1.grid_h == 2 && p1.grid_w == 2);
  CHECK(p1.digest == vision::preprocess_inkling(flat(64, 64, 128), cfg, kPatch, kMaxTokens).digest);
  CHECK(p1.digest != (std::array<uint8_t, 32>{}));
  // one pixel, a pixel's channel, or the grid shape changes the digest
  vision::Picture b = flat(64, 64, 128);
  b.image.rgb[3 * (30 * 64 + 17) + 1] ^= 0x40;
  CHECK(vision::preprocess_inkling(b, cfg, kPatch, kMaxTokens).digest != p1.digest);
  const auto pw = vision::preprocess_inkling(flat(80, 40, 90), cfg, kPatch, kMaxTokens),
             pt = vision::preprocess_inkling(flat(40, 80, 90), cfg, kPatch, kMaxTokens);
  CHECK(pw.bf16 == pt.bf16 && pw.grid_h != pt.grid_h && pw.digest != pt.digest);
  // pinned: the digest of a fixed picture is the Patches digest of its grid and values
  const auto pf = vision::preprocess_inkling(flat(40, 40, 128), cfg, kPatch, kMaxTokens);
  CHECK(pf.bf16.size() == 4800);
  for (uint16_t v : pf.bf16) CHECK(v == 0x3b81);   // (128 - 127.5) / 127.5 = 0.00392157, which bf16 rounds up
  const auto inner = server::sha256(pf.bf16.data(), pf.bf16.size() * 2);   // 9,600 bytes: one chunk
  uint8_t key[44];
  const uint32_t grid[3] = {1, 1, 1};
  std::memcpy(key, grid, 12);
  std::memcpy(key + 12, inner.data(), 32);
  CHECK(pf.digest == server::sha256(key, 44));
  CHECK(pf.digest == vision::patches_digest(1, 1, 1, pf.bf16));

  // layout: a token is [patch row][patch column][pixel row][pixel column][channel]; pixels past the picture are -1
  // normalised, and a pixel of the key's colour is the checkerboard's 204 (even squares) or 153
  vision::Picture ramp = flat(41, 3, 0);
  for (uint32_t y = 0; y < 3; ++y)
    for (uint32_t x = 0; x < 41; ++x)
      for (int c = 0; c < 3; ++c) ramp.image.rgb[3 * (y * 41 + x) + c] = uint8_t(10 * c + 3 * y + x);
  ramp.key = std::array<uint8_t, 3>{12, 22, 32};   // pixels (1, 9) and (2, 6), and (0, 12) in square (0, 1)
  const auto pr = vision::preprocess_inkling(ramp, cfg, kPatch, kMaxTokens);
  CHECK(pr.grid_h == 1 && pr.grid_w == 2);
  auto at = [&](uint32_t token, uint32_t pr_, uint32_t pc, uint32_t y, uint32_t x, int c) {
    return pr.bf16[size_t(token) * 4800 + ((size_t(pr_) * 2 + pc) * 400 + y * 20 + x) * 3 + c];
  };
  auto norm = [](float v) { return common::f32_to_bf16((v - 127.5f) / 127.5f); };
  CHECK(at(0, 0, 0, 2, 5, 1) == norm(float(10 + 3 * 2 + 5)));   // pixel (2, 5)
  CHECK(at(0, 0, 1, 0, 3, 2) == norm(float(20 + 0 + 23)));      // pixel (0, 23): the second patch column
  for (int c = 0; c < 3; ++c) {
    CHECK(at(0, 0, 0, 1, 9, c) == norm(153.0f));   // the key's colour, in the checkerboard's square (0, 1)
    CHECK(at(0, 0, 0, 2, 6, c) == norm(204.0f));   // and again at (2, 6), in square (0, 0)
    CHECK(at(0, 0, 0, 3, 0, c) == norm(-1.0f));    // past the bottom: padding
    CHECK(at(1, 0, 1, 0, 0, c) == norm(-1.0f));    // past the right edge
  }
  CHECK(at(1, 0, 0, 0, 0, 0) == norm(40.0f));      // the second token's first pixel is column 40
  std::printf("layout, digest and token limit: pass\n");

  // random sizes and limits: inkling_grid from the size alone is preprocess_inkling's grid, or both refuse
  std::mt19937 rng(2026);
  int refused = 0;
  for (int i = 0; i < 200; ++i) {
    const uint32_t w = 1 + rng() % 600, h = 1 + rng() % 600, max_tokens = 1 + rng() % 200;
    const vision::Picture pic = flat(w, h, uint8_t(rng()));
    if (uint64_t((h + 39) / 40) * ((w + 39) / 40) > max_tokens) {
      expect_refusal([&] { vision::inkling_grid(h, w, cfg, max_tokens); }, "over the limit");
      expect_refusal([&] { vision::preprocess_inkling(pic, cfg, kPatch, max_tokens); }, "over the limit");
      ++refused;
      continue;
    }
    const vision::InklingGrid g = vision::inkling_grid(h, w, cfg, max_tokens);
    const vision::Patches p = vision::preprocess_inkling(pic, cfg, kPatch, max_tokens);
    CHECK(p.grid_t == 1 && p.grid_h == g.rows && p.grid_w == g.cols && p.tokens(1) == g.tokens());
  }
  CHECK(refused > 0 && refused < 200);
  std::printf("grid: 200 random sizes, the size's grid is preprocess_inkling's (%d refused over the limit)\n", refused);
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 3);
  if (!vision::webp_available()) {
    std::printf("SKIP: libwebp7 (libwebp.so.7) is not installed; the WebP fixtures need it\n");
    return 77;
  }
  g_dir = argv[1];
  g_qwen = argv[2];
  processor_config_cases();
  grid_cases();
  Tally t;
  fixture_cases(t);
  std::printf("fixtures: %d images; %d bit-exact decodes (PNG, WebP, GIF, BMP) and patches (%d with a transparency "
              "key, %d kept whole); %d JPEG: patches from PIL's pixels bit-exact, own decode within %d levels (end to "
              "end within %.4f)\n",
              t.images, t.exact, t.keyed, t.arrays, t.jpeg, t.jpeg_decode_max, double(t.jpeg_patch_max));
  picture_cases();
  std::printf("inkling_image_test: ok\n");
  return 0;
}
