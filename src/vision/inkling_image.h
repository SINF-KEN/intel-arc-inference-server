#pragma once
// Host-side image input for Inkling 2 Mini's vision tower: a request's image bytes -> the pixels the tower reads, as
// transformers' Inkling2ImageProcessor produces them from the picture `load_image` returns (PIL's Image.open,
// exif_transpose, convert("RGB"), which drops an alpha channel but keeps a transparency key colour in `info`). The
// processor then turns a picture that has such a key into RGBA, and its pixels of the key's colour into an 8-pixel
// checkerboard of 204 / 153 (where Qwen's processor paints them white). PNG decodes and the whole preprocess are
// bit-exact against it (tests/vision/inkling_image_test.cc, tools/oracle/inkling2_image_fixtures.py); JPEG pixels
// come from stb_image's decoder, as for decode_image (see image.h).
//
// There is no resize. The picture is padded on the right and bottom, with -1 on the 0..255 scale, to a whole number of
// tiles (size.height x size.width, 40 x 40) and every tile is ONE IMAGE TOKEN:
//
//   rows = ceil(height / tile), cols = ceil(width / tile), tokens = rows * cols
//
// The chat template writes an image as `<|content_image|><|unused_200054|><|end_message|>` (one pad) and the
// processor expands that pad to `tokens` copies - image_token * prod(image_grid_thw), image_grid_thw = [1, rows,
// cols] - so the prompt holds `tokens` consecutive pad ids between `<|content_image|>` and `<|end_message|>`, and the
// model replaces the embedding row of each with one feature row of the tower, in raster order (token r * cols + c is
// the tile at row r, column c). The pads take ordinary 1D positions like any other token; nothing else about an
// image is carried in the prompt. 1,920 x 1,080: 27 x 48 = 1,296 tokens.
//
// Each tile is 4 patches of the tower (a 2 x 2 square of 20 x 20 pixel patches, merge 2): the tower attends over every
// patch of the image (plus a class token) and merges each tile's four patch features into one row.
#include <string>

#include "vision/image.h"

namespace vision {

// processor_config.json's numbers (Inkling2ImageProcessor).
struct InklingProcessorConfig {
  uint32_t tile = 0;   // size.height == size.width: the pixels along one side of an image token's square (40)
  float mean[3] = {}, std[3] = {};
  std::string image_token;   // `<|unused_200054|>`: the one placeholder the chat format writes for an image
};
// Reads <snapshot_dir>/processor_config.json. Throws std::runtime_error naming the file or the field when the file is
// missing, names another image processor or turns off a step the preprocess always runs.
InklingProcessorConfig inkling_processor_config(const std::string& snapshot_dir);

// The tile grid of a height x width picture (ImageInfo's size: from the header, before anything is decoded). Throws
// std::invalid_argument for an empty picture, and for one of more than `max_tokens` tiles, naming its size and tokens.
struct InklingGrid {
  uint32_t rows = 0, cols = 0;
  uint64_t tokens() const { return uint64_t(rows) * cols; }
};
InklingGrid inkling_grid(uint32_t height, uint32_t width, const InklingProcessorConfig& cfg, uint32_t max_tokens);

// The processor's pixel_values for one picture, in Patches: grid_t = 1, grid_h = rows, grid_w = cols (the grid is in
// image tokens, so `tokens(1)` = rows * cols and the server's merge is 1), bf16 [rows * cols][3 * tile * tile] - the
// float32 pixel_values rounded to bf16 (round to nearest even), what the model's `pixel_values.to(patch dtype)`
// feeds the tower - with the cut into patches the model's embeddings make of each token's [40][40][3] tile: a token's
// values are [2][2][20][20][3], the tile's four patches in row-major order and, in a patch, row, column, channel (HWC).
// `patch` is the tower's patch side (20: vision_config.native_patch_size). The digest is Patches' (the grid, then the
// sha256 of each 1 MiB chunk of the values). Throws inkling_grid's refusals before it allocates, and
// std::invalid_argument when the host memory the patches need cannot be allocated.
Patches preprocess_inkling(const Picture& picture, const InklingProcessorConfig& cfg, uint32_t patch,
                           uint32_t max_tokens);

}  // namespace vision
