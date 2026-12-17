#pragma once

// A request's images on the server side (the vision input of the qwen4exp models, Qwen3.8-27B and Inkling 2 Mini): the
// vision side's answer for an image part, and the encoded prompt with each image's one pad expanded - the ids the
// engine prefills, the ids the prefix cache matches, the M-RoPE positions and the embedding rows the image's features
// replace (runtime::PromptMedia).

#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "runtime/prompt_media.h"

namespace server {

// The vision side: b70-serve decodes and preprocesses an image on the host (src/vision) and encodes it with the vision
// tower on the card - the steps a side gives (cli::VisionSide for the Qwen family, cli::InklingVisionSide); the tests'
// fake one makes them up. What every side shares is here: the features of the last images kept by the sha256 of their
// URL (a chat client sends the whole history every turn: an image already seen is neither decoded nor encoded again),
// each image read as far as its header before anything is decoded, the decode and preprocess on the request's own
// thread within a budget of decoded pixels, and one tower run at a time - the only step its lock covers.
class VisionIface {
 public:
  virtual ~VisionIface() = default;
  struct Image {
    uint32_t grid_t = 0, grid_h = 0, grid_w = 0;   // the patch grid
    std::array<uint8_t, 32> digest{};              // sha256 of what the tower saw: the grid and the patches
    std::shared_ptr<const std::vector<uint16_t>> features;   // bf16 [grid_t * grid_h * grid_w / merge^2][hidden]
  };
  // the features kept: about 60 images of 1,920 x 1,080 on the Qwen models (2,040 tokens, 8.4 MB each at Qwen3.8-27B's
  // width), 85 on Inkling 2 Mini (1,296 tokens, 6 MB each)
  static constexpr size_t kKeptBytes = size_t(512) << 20;
  // The pixels the decodes in flight hold: a decode waits while the ones running and it would pass this. A decode
  // peaks at about 6 bytes a pixel (100 MP, the largest decode_image takes: ~600 MB), so the decodes hold at most
  // ~2.4 GB of host memory - four of the largest at once, or any number of smaller ones within it.
  static constexpr uint64_t kDecodingPixels = 400'000'000;

  // An image part's URL read as far as the image's header, no pixel decoded: its tokens in the prompt and what
  // encode() goes on from. Throws std::invalid_argument saying what is wrong with the URL or the header (the
  // request's 400). Thread-safe.
  struct Probe {
    std::array<uint8_t, 32> key{};   // the sha256 of the URL: the features kept for it
    uint32_t tokens = 0;
    uint64_t pixels = 0;             // the decoded picture's (0: the URL's features were kept)
  };
  Probe probe(const std::string& url);
  // The image `probe` read, encoded: its kept features, or decoded and preprocessed on the calling thread and run
  // through the tower, one run at a time across the server. Throws std::invalid_argument for what is wrong with the
  // image (the request's 400), Cancelled when `gone` turns true while it waits for room to decode or before the tower
  // runs, and what the tower throws (a device fault). Thread-safe: the scheduler's requests encode on their HTTP
  // threads.
  struct Cancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
  };
  Image encode(const std::string& url, const Probe& probe, const std::function<bool()>& gone);
  virtual uint32_t pad_id() const = 0;   // config.json's image_token_id: the one pad the chat format writes an image
  virtual uint32_t merge() const = 0;    // the spatial merge: an image's tokens are t * h * w / merge^2

 protected:
  // A side's steps, on the request's thread; each throws std::invalid_argument for what is wrong with the image.
  // header(): the image's tokens and the pixels its decode holds, from its header alone. decode(): the image decoded
  // and preprocessed - the Image's grid and digest (features null) and the patches the tower takes. run(): the tower
  // over them, its features (encode() holds the tower for it).
  struct Header {
    uint32_t tokens = 0;
    uint64_t pixels = 0;
  };
  struct Decoded {
    Image image;
    std::vector<uint16_t> patches;
  };
  virtual Header header(const std::string& url) = 0;
  virtual Decoded decode(const std::string& url) = 0;
  virtual std::vector<uint16_t> run(const Decoded& d) = 0;

 private:
  std::optional<Image> kept(const std::array<uint8_t, 32>& key);   // the features kept for `key`, used now
  std::mutex kept_mu_, tower_mu_, decode_mu_;
  std::list<std::pair<std::array<uint8_t, 32>, Image>> kept_;   // kept_mu_; most recently used first
  size_t bytes_ = 0;                                             // kept_mu_
  std::condition_variable decode_cv_;
  uint64_t decoding_ = 0;   // decode_mu_: the pixels the decodes running hold
};

struct ImagePrompt {
  std::vector<uint32_t> ids;    // each image's pad expanded to its tokens: what the engine prefills
  // `ids` with each image's tokens replaced by ids from its digest (bit 31 set: outside every vocabulary; token j takes
  // the digest's word j % 8) - what the prefix cache matches, in RAM, on disk and in a slot's resident session. The 8
  // keys before an image's first token (the prompt's first 8 when it starts sooner) are also XORed with 31 bits each
  // of the sha256 of its digest: a restore past an image's first token, 8 or more positions into the prompt (every
  // restore point of a chat prompt with an image is), compares 248 bits that depend on the image whatever its token
  // count, and another image in its place restores no further than 8 positions before it
  std::vector<uint32_t> keys;
  std::shared_ptr<runtime::PromptMedia> media;
};

// `ids`: an encoded prompt holding one `pad` id an image, in `images`' order. Positions as transformers'
// Qwen4MoeModel.get_rope_index lays them out: a text token at the running position c on all three axes (then c + 1),
// an image's tokens at (c, c + row, c + col) over its merged grid (then c + max(rows, cols)); the shift is the
// largest position + 1 - the prompt's length, where every generated token sits (p + shift). Throws
// std::invalid_argument when the prompt's pads are not one an image.
ImagePrompt expand_images(const std::vector<uint32_t>& ids, const std::vector<VisionIface::Image>& images, uint32_t pad,
                          uint32_t merge);

// The same for Inkling 2 Mini: its chat template writes `<|content_image|><|unused_200054|><|end_message|>` an image
// part and the processor expands the one pad to the image's token count (t * h * w / merge^2 here: the tower's grid
// of merged tokens). The text model's positions are the token index - image tokens are ordinary positions - so the
// media has no positions (pos empty, shift 0), only the rows; the keys are expand_images'. Throws
// std::invalid_argument when the prompt's pads are not one an image.
ImagePrompt expand_inkling_images(const std::vector<uint32_t>& ids, const std::vector<VisionIface::Image>& images,
                                  uint32_t pad, uint32_t merge);

// `ids` with each image's one pad expanded to its `tokens` pads: the prompt's ids from the images' headers, nothing
// decoded (/tokenize). Throws std::invalid_argument as expand_images does when the prompt's pads are not one an image.
std::vector<uint32_t> expand_pads(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& tokens, uint32_t pad);

}  // namespace server
