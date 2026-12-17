#include "loader/lfm3_loader.h"

#include <cstring>
#include <stdexcept>
#include <string_view>

#include "common/bf16.h"
#include "common/json.h"
#include "common/parallel_for.h"

namespace loader {

std::vector<uint16_t> lfm3_transpose(const uint16_t* w, uint32_t N, uint32_t K) {
  const uint32_t ld = (N + 255) / 256 * 256;
  std::vector<uint16_t> t(size_t(K) * ld, 0);
  common::parallel_for(K / 64, 0, [&](size_t kb) {
    for (uint32_t k = uint32_t(kb) * 64; k < uint32_t(kb + 1) * 64; ++k)
      for (uint32_t n = 0; n < N; ++n) t[size_t(k) * ld + n] = w[size_t(n) * K + k];
  });
  return t;
}

std::vector<uint16_t> lfm3_interleave16(const uint16_t* gate, const uint16_t* up, uint32_t I, uint32_t K) {
  std::vector<uint16_t> t(size_t(K) * 2 * I);
  common::parallel_for(K / 64, 0, [&](size_t kb) {
    for (uint32_t k = uint32_t(kb) * 64; k < uint32_t(kb + 1) * 64; ++k)
      for (uint32_t n = 0; n < 2 * I; ++n) {
        const uint32_t b = n / 32, i = n % 32, src = b * 16 + i % 16;
        t[size_t(k) * 2 * I + n] = (i < 16 ? gate : up)[size_t(src) * K + k];
      }
  });
  return t;
}

Lfm3Checkpoint::Lfm3Checkpoint(const std::string& snapshot)
    : set_(snapshot, /*single_file_ok=*/true) {}

const uint16_t* Lfm3Checkpoint::bf16(const std::string& name, std::vector<uint64_t> shape) const {
  const auto it = set_.tensors().find(kLfm3Root + name);
  if (it == set_.tensors().end()) throw std::runtime_error("d1 checkpoint: no tensor " + std::string(kLfm3Root) + name);
  if (it->second.dtype != "BF16" || it->second.shape != shape)
    throw std::runtime_error("d1 checkpoint: " + std::string(kLfm3Root) + name + " is not a BF16 tensor of the "
                             "engine's shape");
  return reinterpret_cast<const uint16_t*>(set_.data(it->second));
}

std::vector<float> Lfm3Checkpoint::f32(const std::string& name, uint64_t n) const {
  const auto it = set_.tensors().find(kLfm3Root + name);
  if (it == set_.tensors().end()) throw std::runtime_error("d1 checkpoint: no tensor " + std::string(kLfm3Root) + name);
  uint64_t count = 1;
  for (uint64_t s : it->second.shape) count *= s;
  if (it->second.dtype != "BF16" || count != n)
    throw std::runtime_error("d1 checkpoint: " + std::string(kLfm3Root) + name + " is not a BF16 tensor of " +
                             std::to_string(n) + " elements");
  const auto* p = reinterpret_cast<const uint16_t*>(set_.data(it->second));
  std::vector<float> v(n);
  for (uint64_t i = 0; i < n; ++i) v[i] = common::bf16_to_f32(p[i]);
  return v;
}

const Lfm3W8a8Source& lfm3_w8a8_source(const model::Lfm3Desc& d) {
  for (const Lfm3W8a8Source& s : kLfm3W8a8Sources)
    if (d.name == s.model) return s;
  throw std::runtime_error("d1: no W8A8 export of " + d.name);
}

Lfm3W8a8::Lfm3W8a8(const std::string& path, const model::Lfm3Desc& d) : path_(path), file_(path) {
  const auto bad = [&](const std::string& what) { throw std::runtime_error(path + ": " + what); };
  for (auto& [n, t] : SafetensorsSet::parse_header(file_.data(), file_.size())) tensors_.emplace(n, t);
  uint64_t hlen = 0;
  std::memcpy(&hlen, file_.data(), 8);
  data_start_ = 8 + hlen;
  const common::json::Value header =
      common::json::parse(std::string_view(reinterpret_cast<const char*>(file_.data()) + 8, hlen));
  const common::json::Value* meta = header.find("__metadata__");
  const common::json::Value* b70 = meta ? meta->find("b70") : nullptr;
  if (!b70 || !b70->is_string()) bad("no `b70` metadata - not our W8A8 export");
  const common::json::Value m = common::json::parse(b70->str());
  const common::json::Value* fmt = m.find("format");
  const common::json::Value* ver = m.find("version");
  if (!fmt || !fmt->is_string() || fmt->str() != "b70-d1-w8a8" || !ver || !ver->is_number() || ver->num() != 1)
    bad("not format b70-d1-w8a8 version 1");
  const Lfm3W8a8Source& src = lfm3_w8a8_source(d);
  const common::json::Value* model = m.find("model");
  const common::json::Value* repo = model ? model->find("repo") : nullptr;
  const common::json::Value* rev = model ? model->find("revision") : nullptr;
  if (!repo || !repo->is_string() || !rev || !rev->is_string() || repo->str() != src.repo || rev->str() != src.revision)
    bad("quantised from " + (repo && repo->is_string() ? repo->str() : std::string("?")) + " at " +
        (rev && rev->is_string() ? rev->str() : std::string("?")) + ", not " + d.name + "'s " + src.repo + " at " +
        src.revision);
  const common::json::Value* types = model->find("layer_types");
  if (!types || !types->is_array() || types->arr().size() != d.layers) bad("its layer types are not the checkpoint's");
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string t = types->arr()[l].is_string() ? types->arr()[l].str() : "";
    const model::Lfm3Layer k = d.kinds[l];
    const char* want = k == model::Lfm3Layer::Conv ? "conv" : k == model::Lfm3Layer::Full ? "full_attention"
                                                                                            : "sliding_attention";
    if (t != want)
      bad("layer " + std::to_string(l) + "'s type is not the checkpoint's");
  }
  for (const auto& [n, t] : tensors_)
    if (data_start_ + t.end > file_.size()) bad("tensor " + n + " runs past the end of the file");
}

Lfm3W8a8::Linear Lfm3W8a8::linear(const std::string& name, uint32_t N, uint32_t K) const {
  const uint32_t Kq = (K + 1023) / 1024 * 1024, Np = (N + 1023) / 1024 * 1024;
  const auto w = tensors_.find(name + ".w8"), s = tensors_.find(name + ".ws");
  if (w == tensors_.end() || s == tensors_.end()) throw std::runtime_error(path_ + ": no " + name + ".w8 / .ws");
  if (w->second.dtype != "I8" || w->second.shape != std::vector<uint64_t>{Kq / 4, Np, 4} || s->second.dtype != "F32" ||
      s->second.shape != std::vector<uint64_t>{Np})
    throw std::runtime_error(path_ + ": " + name + " is not int8 [" + std::to_string(Kq / 4) + "][" +
                             std::to_string(Np) + "][4] with fp32 [" + std::to_string(Np) + "] scales");
  return {file_.data() + data_start_ + w->second.begin,
          reinterpret_cast<const float*>(file_.data() + data_start_ + s->second.begin), Kq, Np};
}

}  // namespace loader
