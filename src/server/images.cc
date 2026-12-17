#include "server/images.h"

#include <algorithm>
#include <stdexcept>

#include "server/sha256.h"

namespace server {

namespace {
// the key of an image's token j: the digest's 32-bit word j % 8 with bit 31 set (outside every vocabulary)
uint32_t image_key(const std::array<uint8_t, 32>& digest, uint32_t j) {
  const uint8_t* w = digest.data() + 4 * (j % 8);
  return 0x80000000u | ((uint32_t(w[0]) << 24 | uint32_t(w[1]) << 16 | uint32_t(w[2]) << 8 | w[3]) & 0x7fffffffu);
}

// The 8 keys before the image's first token at `at` (the prompt's first 8 when it starts sooner) XORed with the words
// of the sha256 of its digest, bit 31 set: a restore past the image's first token, 8 or more positions into the
// prompt, compares 8 keys that each hold 31 bits of it, whatever the image's token count. A fixed mask per key keeps
// the keys of different text apart.
void key_window(std::vector<uint32_t>& keys, uint32_t at, const std::array<uint8_t, 32>& digest) {
  const std::array<uint8_t, 32> mask = sha256(digest.data(), digest.size());
  const size_t from = at >= 8 ? at - 8 : 0, to = std::min(keys.size(), from + 8);
  for (size_t p = from; p < to; ++p) keys[p] ^= image_key(mask, uint32_t(p - from));
}
}  // namespace

ImagePrompt expand_images(const std::vector<uint32_t>& ids, const std::vector<VisionIface::Image>& images, uint32_t pad,
                          uint32_t merge) {
  const size_t pads = size_t(std::count(ids.begin(), ids.end(), pad));
  if (pads != images.size())
    throw std::invalid_argument("the prompt holds " + std::to_string(pads) + " image pads for " +
                                std::to_string(images.size()) + " images");
  ImagePrompt out;
  out.media = std::make_shared<runtime::PromptMedia>();
  runtime::PromptMedia& m = *out.media;
  uint32_t c = 0, top = 0;   // the running position, the largest given
  size_t k = 0;
  for (const uint32_t id : ids) {
    if (id != pad) {
      out.ids.push_back(id);
      out.keys.push_back(id);
      m.pos.push_back({c, c, c});
      top = std::max(top, c++);
      continue;
    }
    const VisionIface::Image& im = images[k++];
    const uint32_t rows = im.grid_h / merge, cols = im.grid_w / merge;
    m.rows.push_back({uint32_t(out.ids.size()), *im.features});
    uint32_t j = 0;   // the image's token: its key is the digest's 32-bit word j % 8
    for (uint32_t t = 0; t < im.grid_t; ++t)
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t col = 0; col < cols; ++col, ++j) {
          out.ids.push_back(pad);
          out.keys.push_back(image_key(im.digest, j));
          m.pos.push_back({c + t, c + r, c + col});
          top = std::max({top, c + t, c + r, c + col});
        }
    c += std::max(rows, cols);
  }
  m.shift = int32_t(int64_t(top) + 1 - int64_t(out.ids.size()));
  for (size_t i = 0; i < images.size(); ++i) key_window(out.keys, m.rows[i].at, images[i].digest);
  return out;
}

ImagePrompt expand_inkling_images(const std::vector<uint32_t>& ids, const std::vector<VisionIface::Image>& images,
                                  uint32_t pad, uint32_t merge) {
  const size_t pads = size_t(std::count(ids.begin(), ids.end(), pad));
  if (pads != images.size())
    throw std::invalid_argument("the prompt holds " + std::to_string(pads) + " image pads for " +
                                std::to_string(images.size()) + " images");
  ImagePrompt out;
  out.media = std::make_shared<runtime::PromptMedia>();
  size_t k = 0;
  for (const uint32_t id : ids) {
    if (id != pad) {
      out.ids.push_back(id);
      out.keys.push_back(id);
      continue;
    }
    const VisionIface::Image& im = images[k++];
    const uint32_t tokens = im.grid_t * (im.grid_h / merge) * (im.grid_w / merge);
    out.media->rows.push_back({uint32_t(out.ids.size()), *im.features});
    for (uint32_t j = 0; j < tokens; ++j) {
      out.ids.push_back(pad);
      out.keys.push_back(image_key(im.digest, j));
    }
  }
  for (size_t i = 0; i < images.size(); ++i) key_window(out.keys, out.media->rows[i].at, images[i].digest);
  return out;
}

}  // namespace server
