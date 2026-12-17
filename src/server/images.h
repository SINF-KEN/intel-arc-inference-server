#pragma once

// A request's images on the server side (the vision input of the qwen4exp models, Qwen3.8-27B and Inkling 2 Mini): the
// vision side's answer for an image part, and the encoded prompt with each image's one pad expanded - the ids the
// engine prefills, the ids the prefix cache matches, the M-RoPE positions and the embedding rows the image's features
// replace (runtime::PromptMedia).

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "runtime/prompt_media.h"

namespace server {

// The vision side: b70-serve decodes and preprocesses an image on the host (src/vision) and encodes it with the vision
// tower on the card; the tests' fake one makes features up.
struct VisionIface {
  virtual ~VisionIface() = default;
  struct Image {
    uint32_t grid_t = 0, grid_h = 0, grid_w = 0;   // the patch grid
    std::array<uint8_t, 32> digest{};              // sha256 of what the tower saw: the grid and the patches
    std::shared_ptr<const std::vector<uint16_t>> features;   // bf16 [grid_t * grid_h * grid_w / merge^2][hidden]
  };
  // The image a content part's URL names, encoded. Throws std::invalid_argument saying what is wrong with the URL or
  // the image (the request's 400). Thread-safe: the scheduler's requests encode on their HTTP threads.
  virtual Image encode(const std::string& url) = 0;
  virtual uint32_t pad_id() const = 0;   // config.json's image_token_id: the one pad the chat format writes an image
  virtual uint32_t merge() const = 0;    // the spatial merge: an image's tokens are t * h * w / merge^2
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

}  // namespace server
