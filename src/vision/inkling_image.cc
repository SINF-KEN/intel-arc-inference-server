#include "vision/inkling_image.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "common/bf16.h"
#include "common/json.h"
#include "common/parallel_for.h"

namespace vision {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument(what); }

}  // namespace

InklingProcessorConfig inkling_processor_config(const std::string& snapshot_dir) {
  const std::string path = snapshot_dir + "/processor_config.json";
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error(path + ": cannot read the image processor's configuration");
  std::stringstream text;
  text << in.rdbuf();
  const common::json::Value doc = common::json::parse(text.str());
  if (!doc.is_object()) throw std::runtime_error(path + ": expected a JSON object");
  const common::json::Value* proc = doc.find("image_processor");
  if (proc == nullptr || !proc->is_object()) throw std::runtime_error(path + ": field \"image_processor\" is missing");

  const common::json::Value* type = proc->find("image_processor_type");
  if (type == nullptr || !type->is_string() || type->str() != "Inkling2ImageProcessor")
    throw std::runtime_error(path + ": field \"image_processor.image_processor_type\" must be Inkling2ImageProcessor "
                                    "(the only image processor this vision tower reads)");
  // The steps the preprocess always runs: a config that turns one off would be served wrongly.
  for (const char* step : {"do_rescale", "do_normalize", "do_convert_rgb"})
    if (const common::json::Value* v = proc->find(step); v != nullptr && !(v->is_bool() && v->boolean()))
      throw std::runtime_error(path + ": field \"image_processor." + step +
                               "\" is off, which this server does not implement");
  if (const common::json::Value* v = proc->find("rescale_factor");
      v != nullptr && !(v->is_number() && v->num() == 1.0 / 255.0))
    throw std::runtime_error(path + ": field \"image_processor.rescale_factor\" must be 1/255");

  InklingProcessorConfig cfg;
  const common::json::Value* size = proc->find("size");
  if (size == nullptr || !size->is_object())
    throw std::runtime_error(path + ": field \"image_processor.size\" must be an object");
  const common::json::Value* height = size->find("height");
  const common::json::Value* width = size->find("width");
  for (const common::json::Value* v : {height, width})
    if (v == nullptr || !v->is_number() || v->num() < 1 || v->num() > 65536 || v->num() != std::floor(v->num()))
      throw std::runtime_error(path +
                               ": fields \"image_processor.size.height\" and \"width\" must be positive integers");
  if (height->num() != width->num())
    throw std::runtime_error(path +
                             ": \"image_processor.size\" must be square: an image token is a square tile of pixels");
  cfg.tile = uint32_t(height->num());
  for (const char* key : {"image_mean", "image_std"}) {
    const common::json::Value* v = proc->find(key);
    if (v == nullptr || !v->is_array() || v->arr().size() != 3)
      throw std::runtime_error(path + ": field \"image_processor." + key + "\" must be three numbers");
    for (size_t c = 0; c < 3; ++c) {
      if (!v->arr()[c].is_number())
        throw std::runtime_error(path + ": field \"image_processor." + key + "\" must be three numbers");
      (key[6] == 'm' ? cfg.mean : cfg.std)[c] = float(v->arr()[c].num());
    }
  }
  for (float s : cfg.std)
    if (s == 0) throw std::runtime_error(path + ": field \"image_processor.image_std\" has a zero");
  const common::json::Value* token = doc.find("image_token");
  if (token == nullptr || !token->is_string() || token->str().empty())
    throw std::runtime_error(path + ": field \"image_token\" must name the placeholder token");
  cfg.image_token = token->str();
  return cfg;
}

InklingGrid inkling_grid(uint32_t height, uint32_t width, const InklingProcessorConfig& cfg, uint32_t max_tokens) {
  if (height == 0 || width == 0) refuse("image has no pixels");
  const InklingGrid grid{(height + cfg.tile - 1) / cfg.tile, (width + cfg.tile - 1) / cfg.tile};
  if (grid.tokens() > max_tokens)
    refuse("image is " + std::to_string(width) + " x " + std::to_string(height) + " pixels: " +
           std::to_string(grid.cols) + " x " + std::to_string(grid.rows) + " = " + std::to_string(grid.tokens()) +
           " image tokens (" + std::to_string(cfg.tile) + " x " + std::to_string(cfg.tile) +
           " pixels each), over the limit of " + std::to_string(max_tokens) +
           ": send a smaller image or raise --vision-max-pixels");
  return grid;
}

Patches preprocess_inkling(const Picture& picture, const InklingProcessorConfig& cfg, uint32_t patch,
                           uint32_t max_tokens) try {
  const Image& im = picture.image;
  const uint32_t tile = cfg.tile;
  if (patch == 0 || tile % patch != 0) refuse("the patch size does not divide the image token's tile");
  const InklingGrid grid = inkling_grid(im.height, im.width, cfg, max_tokens);

  // The processor folds the 1/255 rescale into mean and std in float32, then computes (x - mean) / std on the float32
  // pixel: the 256 possible results per channel, and that of the -1 it pads with, rounded to bf16 once.
  const float fold = float(1.0 / (1.0 / 255.0));
  uint16_t lut[3][256], pad[3];
  for (int c = 0; c < 3; ++c) {
    const float mean = cfg.mean[c] * fold, std = cfg.std[c] * fold;
    for (int v = 0; v < 256; ++v) lut[c][v] = common::f32_to_bf16((float(v) - mean) / std);
    pad[c] = common::f32_to_bf16((-1.0f - mean) / std);
  }

  Patches out;
  out.grid_t = 1;
  out.grid_h = grid.rows;
  out.grid_w = grid.cols;
  const uint32_t split = tile / patch;
  const size_t token_values = size_t(3) * tile * tile;
  out.bf16.resize(size_t(grid.tokens()) * token_values);
  // A token is its tile's split x split patches in row-major order, each patch row by row, a pixel's three channels
  // together. A pixel of the transparency key's colour is the processor's checkerboard of 204 and 153 (8-pixel
  // squares); a pixel past the picture is padding.
  common::parallel_for(size_t(grid.tokens()), 0, [&](size_t token) {
    const uint32_t tr = uint32_t(token / grid.cols), tc = uint32_t(token % grid.cols);
    uint16_t* dst = &out.bf16[token * token_values];
    for (uint32_t pr = 0; pr < split; ++pr)
      for (uint32_t pc = 0; pc < split; ++pc)
        for (uint32_t y = 0; y < patch; ++y)
          for (uint32_t x = 0; x < patch; ++x, dst += 3) {
            const uint32_t gy = tr * tile + pr * patch + y, gx = tc * tile + pc * patch + x;
            if (gy >= im.height || gx >= im.width) {
              for (int c = 0; c < 3; ++c) dst[c] = pad[c];
              continue;
            }
            const uint8_t* px = &im.rgb[3 * (size_t(gy) * im.width + gx)];
            const bool clear = picture.key && std::memcmp(px, picture.key->data(), 3) == 0;
            const uint8_t background = ((gy / 8 + gx / 8) % 2 == 0) ? 204 : 153;
            for (int c = 0; c < 3; ++c) dst[c] = lut[c][clear ? background : px[c]];
          }
  });
  out.digest = patches_digest(out.grid_t, out.grid_h, out.grid_w, out.bf16);
  return out;
} catch (const std::bad_alloc&) {
  // the patches of an image this size cannot be allocated: the image's size at fault, refused as its other faults are
  refuse("image needs more host memory to preprocess than the server can allocate: send a smaller image");
}

}  // namespace vision
