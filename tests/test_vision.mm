// Unit + Metal 4 GPU parity tests for DeepSeek-V4.1-Flash vision:
//   1. arch_vl_embed, arch_engram_gate (vl_mask), and arch_router_topk_vl (bias_vl) kernels
//   2. Self-contained synthetic 2-layer SigLIP2 mmproj GGUF + ImageIO PNG decode + Metal 4 ViT/Aligner vs CPU FP64 reference
//      + projector-width/buffer-bounds guardrails + pre-decode image budget & HTTP 4xx rejection tests
//   3. Optional real 32-layer mmproj load + golden parity check when $MACSEEK_MODEL / $MACSEEK_MMPROJ is configured
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/env.hpp"
#include "core/metal.hpp"
#include "core/timer.hpp"
#include "gguf/gguf.hpp"
#include "kernels/arch.hpp"
#include "model/ds41.hpp"
#include "model/vision.hpp"
#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

uint16_t f32_to_bf16(float v) {
  uint32_t u = std::bit_cast<uint32_t>(v);
  if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  return std::bit_cast<float>((uint32_t)b << 16);
}

struct SynthTensor {
  std::string name;
  std::vector<uint64_t> ne;  // ggml order
  uint32_t gtype = 0;        // 0 = F32, 30 = BF16
  std::vector<uint8_t> raw;
  std::vector<float> f32;    // dequantized [rows * cols] row-major
};

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
  const uint8_t* p = (const uint8_t*)&v;
  b.insert(b.end(), p, p + 4);
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
  const uint8_t* p = (const uint8_t*)&v;
  b.insert(b.end(), p, p + 8);
}
void write_str(std::vector<uint8_t>& b, const std::string& s) {
  write_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}
void write_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
  write_str(b, k);
  write_u32(b, 4);  // GGUF_TYPE_UINT32
  write_u32(b, v);
}
void write_kv_i64(std::vector<uint8_t>& b, const std::string& k, int64_t v) {
  write_str(b, k);
  write_u32(b, 11);  // GGUF_TYPE_INT64
  write_u64(b, (uint64_t)v);
}
void write_kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) {
  write_str(b, k);
  write_u32(b, 6);  // GGUF_TYPE_FLOAT32
  write_u32(b, std::bit_cast<uint32_t>(v));
}

SynthTensor make_tensor(const std::string& name, std::vector<uint64_t> ne, bool as_bf16, uint64_t& seed, float scale) {
  SynthTensor t;
  t.name = name;
  t.ne = ne;
  t.gtype = as_bf16 ? 30u : 0u;
  size_t nel = 1;
  for (uint64_t d : ne) nel *= (size_t)d;
  t.f32.resize(nel);
  if (as_bf16) t.raw.resize(nel * 2);
  else t.raw.resize(nel * 4);
  for (size_t i = 0; i < nel; i++) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    float v = ((float)(int32_t)(seed >> 32) / 2147483648.0f) * scale;
    if (as_bf16) {
      uint16_t bf = f32_to_bf16(v);
      memcpy(t.raw.data() + i * 2, &bf, 2);
      t.f32[i] = bf16_to_f32(bf);
    } else {
      memcpy(t.raw.data() + i * 4, &v, 4);
      t.f32[i] = v;
    }
  }
  return t;
}

enum class SynthWeightMode { BF16, Q8_0, F16, F32 };

SynthTensor make_tensor_f16(const std::string& name, std::vector<uint64_t> ne, uint64_t& seed, float scale) {
  SynthTensor t;
  t.name = name;
  t.ne = ne;
  t.gtype = 1u;  // GGML_TYPE_F16
  size_t nel = 1;
  for (uint64_t d : ne) nel *= (size_t)d;
  t.raw.resize(nel * 2);
  t.f32.resize(nel);
  for (size_t i = 0; i < nel; i++) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    float v = ((float)(int32_t)(seed >> 32) / 2147483648.0f) * scale;
    const _Float16 h = (_Float16)v;
    uint16_t h_bits;
    memcpy(&h_bits, &h, 2);
    memcpy(t.raw.data() + i * 2, &h_bits, 2);
    // VisionEncoder::load stores linear weights as BF16; mirror that in the CPU reference.
    t.f32[i] = bf16_to_f32(f32_to_bf16((float)h));
  }
  return t;
}

SynthTensor make_tensor_q8_0(const std::string& name, std::vector<uint64_t> ne, uint64_t& seed, float scale) {
  SynthTensor t;
  t.name = name;
  t.ne = ne;
  t.gtype = 8u;  // GGML_TYPE_Q8_0
  size_t nel = 1;
  for (uint64_t d : ne) nel *= (size_t)d;
  CHECK(nel % 32 == 0);
  const size_t nblocks = nel / 32;
  t.raw.resize(nblocks * 34);
  t.f32.resize(nel);
  for (size_t b = 0; b < nblocks; b++) {
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
      seed = seed * 6364136223846793005ull + 1442695040888963407ull;
      vals[i] = ((float)(int32_t)(seed >> 32) / 2147483648.0f) * scale;
      amax = std::max(amax, std::fabs(vals[i]));
    }
    const float d = amax > 0.0f ? amax / 127.0f : 1.0f;
    const _Float16 h = (_Float16)d;
    const uint16_t d_bits = std::bit_cast<uint16_t>(h);
    memcpy(t.raw.data() + b * 34, &d_bits, 2);
    const float d_quant = (float)h;
    for (int i = 0; i < 32; i++) {
      int q = (int)std::lrintf(vals[i] / d);
      q = std::clamp(q, -127, 127);
      t.raw[b * 34 + 2 + (size_t)i] = (uint8_t)(int8_t)q;
      // read_bf16_into() stores the dequantized values as BF16; mirror that in the CPU reference.
      t.f32[b * 32 + (size_t)i] = bf16_to_f32(f32_to_bf16(d_quant * (float)q));
    }
  }
  return t;
}

std::vector<uint8_t> make_test_image(int w, int h, CFStringRef uti = CFSTR("public.png")) {
  std::vector<uint8_t> rgba((size_t)w * h * 4, 255);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      uint8_t* p = rgba.data() + ((size_t)y * w + x) * 4;
      p[0] = (uint8_t)((x * 255) / std::max(1, w - 1));
      p[1] = (uint8_t)((y * 255) / std::max(1, h - 1));
      p[2] = (uint8_t)(((x ^ y) * 5) & 255);
      p[3] = 255;
    }
  }
  NSMutableData* out = [NSMutableData data];
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGContextRef ctx = CGBitmapContextCreate(rgba.data(), (size_t)w, (size_t)h, 8, (size_t)w * 4, cs,
                                           (CGBitmapInfo)kCGImageAlphaPremultipliedLast | (CGBitmapInfo)kCGBitmapByteOrder32Big);
  CGImageRef img = CGBitmapContextCreateImage(ctx);
  CGImageDestinationRef dst = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)out, uti, 1, nullptr);
  CGImageDestinationAddImage(dst, img, nullptr);
  bool ok = CGImageDestinationFinalize(dst);
  CFRelease(dst);
  CGImageRelease(img);
  CGContextRelease(ctx);
  CGColorSpaceRelease(cs);
  CHECK(ok);
  const uint8_t* bytes = (const uint8_t*)[out bytes];
  return std::vector<uint8_t>(bytes, bytes + [out length]);
}

std::vector<uint8_t> make_test_png(int w, int h) { return make_test_image(w, h, CFSTR("public.png")); }
std::vector<uint8_t> make_test_jpeg(int w, int h) { return make_test_image(w, h, CFSTR("public.jpeg")); }
std::vector<uint8_t> make_test_tiff(int w, int h) { return make_test_image(w, h, CFSTR("public.tiff")); }
std::vector<uint8_t> make_test_bmp(int w, int h) { return make_test_image(w, h, CFSTR("com.microsoft.bmp")); }
std::vector<uint8_t> make_test_gif(int w, int h) { return make_test_image(w, h, CFSTR("com.compuserve.gif")); }

std::vector<uint8_t> make_test_pdf(int w, int h) {
  NSMutableData* out = [NSMutableData data];
  CGDataConsumerRef consumer = CGDataConsumerCreateWithCFData((__bridge CFMutableDataRef)out);
  CHECK(consumer != nullptr);
  CGRect media_box = CGRectMake(0, 0, w, h);
  CGContextRef pdf = CGPDFContextCreate(consumer, &media_box, nullptr);
  CGDataConsumerRelease(consumer);
  CHECK(pdf != nullptr);
  CGPDFContextBeginPage(pdf, nullptr);
  CGContextSetRGBFillColor(pdf, 0.2, 0.4, 0.8, 1.0);
  CGContextFillRect(pdf, media_box);
  CGPDFContextEndPage(pdf);
  CGPDFContextClose(pdf);
  CGContextRelease(pdf);
  const uint8_t* bytes = (const uint8_t*)[out bytes];
  CHECK([out length] > 0);
  return std::vector<uint8_t>(bytes, bytes + [out length]);
}

std::string write_bad_mmproj_meta(int64_t n_layers, int64_t patch_size, int64_t downsample, int64_t min_pixels,
                                  int64_t dim = 128, int64_t n_heads = 2, int64_t inter_dim = 256,
                                  int64_t proj_dim = 256) {
  std::vector<uint8_t> gguf;
  gguf.insert(gguf.end(), {'G', 'G', 'U', 'F'});
  write_u32(gguf, 3);
  write_u64(gguf, 0);  // 0 tensors
  write_u64(gguf, 9);  // 9 metadata KVs
  write_kv_i64(gguf, "clip.vision.block_count", n_layers);
  write_kv_i64(gguf, "clip.vision.embedding_length", dim);
  write_kv_i64(gguf, "clip.vision.attention.head_count", n_heads);
  write_kv_i64(gguf, "clip.vision.feed_forward_length", inter_dim);
  write_kv_i64(gguf, "clip.vision.patch_size", patch_size);
  write_kv_i64(gguf, "clip.vision.projection_dim", proj_dim);
  write_kv_i64(gguf, "clip.vision.projector.scale_factor", downsample);
  write_kv_i64(gguf, "clip.vision.image_min_pixels", min_pixels);
  write_kv_f32(gguf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
  while (gguf.size() % 32 != 0) gguf.push_back(0);
  char tmpl[] = "/tmp/macseek_bad_mmproj_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  size_t off = 0;
  while (off < gguf.size()) {
    ssize_t w = write(fd, gguf.data() + off, gguf.size() - off);
    CHECK(w > 0);
    off += (size_t)w;
  }
  close(fd);
  return std::string(tmpl);
}

std::string write_raw_temp_file(const void* data, size_t len) {
  char tmpl[] = "/tmp/macseek_bad_gguf_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  const uint8_t* p = (const uint8_t*)data;
  size_t off = 0;
  while (off < len) {
    ssize_t w = write(fd, p + off, len - off);
    CHECK(w > 0);
    off += (size_t)w;
  }
  close(fd);
  return std::string(tmpl);
}

uint32_t png_crc32(const uint8_t* data, size_t len) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; i++) {
    c ^= data[i];
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (-(int32_t)(c & 1u)));
  }
  return c ^ 0xFFFFFFFFu;
}

void append_be32(std::vector<uint8_t>& b, uint32_t v) {
  b.push_back((uint8_t)((v >> 24) & 0xFFu));
  b.push_back((uint8_t)((v >> 16) & 0xFFu));
  b.push_back((uint8_t)((v >> 8) & 0xFFu));
  b.push_back((uint8_t)(v & 0xFFu));
}

void append_png_chunk(std::vector<uint8_t>& b, const char type[4], const uint8_t* payload, size_t len) {
  append_be32(b, (uint32_t)len);
  const size_t t_off = b.size();
  b.insert(b.end(), type, type + 4);
  if (len > 0) b.insert(b.end(), payload, payload + len);
  append_be32(b, png_crc32(b.data() + t_off, 4 + len));
}

// Tiny (< 70 B) valid PNG container advertising arbitrary (w x h) dimensions in IHDR without pixel payload allocation.
std::vector<uint8_t> make_png_header_bomb(uint32_t w, uint32_t h) {
  std::vector<uint8_t> b = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  std::vector<uint8_t> ihdr;
  append_be32(ihdr, w);
  append_be32(ihdr, h);
  ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // 8-bit RGB, deflate, standard filter, non-interlaced
  append_png_chunk(b, "IHDR", ihdr.data(), ihdr.size());
  const uint8_t idat_min[] = {0x78, 0x9C, 0x63, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01};
  append_png_chunk(b, "IDAT", idat_min, sizeof(idat_min));
  append_png_chunk(b, "IEND", nullptr, 0);
  return b;
}

// Valid 4x4 lossless WebP (VP8L) with odd chunk size + RIFF even-padding byte.
std::vector<uint8_t> make_test_webp_4x4() {
  return {
      'R', 'I', 'F', 'F', 30, 0, 0, 0, 'W', 'E', 'B', 'P',
      'V', 'P', '8', 'L', 17, 0, 0, 0,
      0x2F, 0x03, 0xC0, 0x00, 0x00, 0x07, 0x50, 0x8A, 0x2A,
      0xD4, 0xA3, 0xFF, 0x81, 0x88, 0xE8, 0x7F, 0x00, 0x00,
  };
}

// Minimal JPEG header bomb with an APP1 segment containing an embedded fake 16x16 SOF0 before the real SOF0.
std::vector<uint8_t> make_jpeg_header_bomb(uint16_t w, uint16_t h) {
  std::vector<uint8_t> b = {0xFF, 0xD8};
  // APP1 segment (length = 17: 2 len bytes + "Exif\0\0" + fake FF C0 00 0B 08 00 10 00 10)
  const uint8_t app1[] = {
      0xFF, 0xE1, 0x00, 0x11,
      'E', 'x', 'i', 'f', 0x00, 0x00,
      0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x10,
  };
  b.insert(b.end(), app1, app1 + sizeof(app1));
  // Real SOF0 segment advertising (w x h)
  const uint8_t sof0[] = {
      0xFF, 0xC0, 0x00, 0x0B, 0x08,
      (uint8_t)(h >> 8), (uint8_t)(h & 0xFFu),
      (uint8_t)(w >> 8), (uint8_t)(w & 0xFFu),
      0x01, 0x01, 0x11, 0x00,
  };
  b.insert(b.end(), sof0, sof0 + sizeof(sof0));
  b.push_back(0xFF);
  b.push_back(0xD9);
  return b;
}

// Minimal 30-byte extended WebP (VP8X) header bomb advertising arbitrary 24-bit canvas dimensions.
std::vector<uint8_t> make_webp_vp8x_header_bomb(uint32_t w, uint32_t h) {
  const uint32_t wm1 = w - 1;
  const uint32_t hm1 = h - 1;
  return {
      'R', 'I', 'F', 'F', 22, 0, 0, 0, 'W', 'E', 'B', 'P',
      'V', 'P', '8', 'X', 10, 0, 0, 0,
      0x02, 0x00, 0x00, 0x00,  // flags (e.g. animation)
      (uint8_t)(wm1 & 0xFFu), (uint8_t)((wm1 >> 8) & 0xFFu), (uint8_t)((wm1 >> 16) & 0xFFu),
      (uint8_t)(hm1 & 0xFFu), (uint8_t)((hm1 >> 8) & 0xFFu), (uint8_t)((hm1 >> 16) & 0xFFu),
  };
}

// Minimal 54-byte BITMAPINFOHEADER BMP header advertising (w x h_signed), supporting top-down negative height.
std::vector<uint8_t> make_bmp_header_bomb(int32_t w, int32_t h_signed) {
  std::vector<uint8_t> b(54, 0);
  b[0] = 'B';
  b[1] = 'M';
  const uint32_t bf_size = 54;
  const uint32_t bf_off = 54;
  const uint32_t dib_size = 40;
  const uint16_t planes = 1;
  const uint16_t bpp = 24;
  memcpy(b.data() + 2, &bf_size, 4);
  memcpy(b.data() + 10, &bf_off, 4);
  memcpy(b.data() + 14, &dib_size, 4);
  memcpy(b.data() + 18, &w, 4);
  memcpy(b.data() + 22, &h_signed, 4);
  memcpy(b.data() + 26, &planes, 2);
  memcpy(b.data() + 28, &bpp, 2);
  return b;
}

// Valid small top-down (negative biHeight) 24-bit RGB BMP.
std::vector<uint8_t> make_valid_top_down_bmp(int w, int h) {
  const uint32_t row_stride = (uint32_t)(((w * 3) + 3) & ~3);
  const uint32_t px_bytes = row_stride * (uint32_t)h;
  const uint32_t bf_size = 54 + px_bytes;
  std::vector<uint8_t> b = make_bmp_header_bomb((int32_t)w, -(int32_t)h);
  memcpy(b.data() + 2, &bf_size, 4);
  memcpy(b.data() + 34, &px_bytes, 4);
  b.resize(bf_size, 0x40);
  return b;
}

std::string b64_encode(const uint8_t* data, size_t len) {
  static const char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    uint32_t v = (uint32_t)data[i] << 16;
    if (i + 1 < len) v |= (uint32_t)data[i + 1] << 8;
    if (i + 2 < len) v |= (uint32_t)data[i + 2];
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back(i + 1 < len ? kTab[(v >> 6) & 63] : '=');
    out.push_back(i + 2 < len ? kTab[v & 63] : '=');
  }
  return out;
}

std::string make_data_url(const std::vector<uint8_t>& png_bytes) {
  return "data:image/png;base64," + b64_encode(png_bytes.data(), png_bytes.size());
}

std::unique_ptr<tok::Tokenizer> make_synth_tokenizer() {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "deepseek-v3";
  vd.bos = 0;
  vd.eos = 1;
  vd.tokens.assign((size_t)ds41::kImageTokenId + 1, "");
  vd.types.assign((size_t)ds41::kImageTokenId + 1, tok::kTokUnused);
  auto set_tok = [&](int32_t id, const std::string& text, tok::TokenType ty) {
    vd.tokens[(size_t)id] = text;
    vd.types[(size_t)id] = ty;
  };
  set_tok(0, "<｜begin▁of▁sentence｜>", tok::kTokControl);
  set_tok(1, "<｜end▁of▁sentence｜>", tok::kTokControl);
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    set_tok(2 + b, s, tok::kTokNormal);
  }
  set_tok(258, "<｜System｜>", tok::kTokControl);
  set_tok(259, "<｜User｜>", tok::kTokControl);
  set_tok(260, "<｜Assistant｜>", tok::kTokControl);
  set_tok(261, "<think>", tok::kTokUserDefined);
  set_tok(262, "</think>", tok::kTokUserDefined);
  set_tok(ds41::kImageTokenId, "<｜deepseek_image｜>", tok::kTokUserDefined);
  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  CHECK(tk->init(std::move(vd), &err) && err.empty());
  return tk;
}

struct HttpResp {
  int status = 0;
  std::string body;
};

HttpResp http_post_json(int port, const std::string& path, const std::string& body) {
  HttpResp r;
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  CHECK(connect(fd, (sockaddr*)&a, sizeof(a)) == 0);
  std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                    "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  CHECK(server::send_all(fd, req.data(), req.size()));
  std::string buf;
  char tmp[8192];
  while (true) {
    ssize_t k = recv(fd, tmp, sizeof(tmp), 0);
    if (k <= 0) break;
    buf.append(tmp, (size_t)k);
  }
  close(fd);
  size_t he = buf.find("\r\n\r\n");
  CHECK(he != std::string::npos && he >= 12);
  r.status = atoi(buf.c_str() + 9);
  r.body = buf.substr(he + 4);
  return r;
}

class TestVisionBackend final : public server::Backend {
 public:
  TestVisionBackend(const tok::Tokenizer& tk, ds41::VisionEncoder* ve, int model_dim)
      : tk_(tk), ve_(ve), model_dim_(model_dim) {}
  void set_model_dim(int dim) { model_dim_ = dim; }
  std::string model_id() const override { return "test-vision"; }
  server::BackendCapabilities capabilities() const override {
    server::BackendCapabilities c;
    if (ve_) {
      const auto& lim = ve_->limits();
      c.vision_loaded = true;
      c.max_images_per_request = lim.max_images_per_request;
      c.max_image_edge = lim.max_image_edge;
      c.max_image_pixels = lim.max_image_pixels;
      c.max_request_pixels = lim.max_request_pixels;
      c.max_image_bytes = lim.max_image_bytes;
    }
    return c;
  }
  bool inspect_image_header(const uint8_t* bytes, size_t len, int& width, int& height,
                            std::string* err, int* http_status) const override {
    if (http_status) *http_status = 400;
    width = 0;
    height = 0;
    if (!ve_) {
      if (err) *err = "vision projector is not loaded";
      return false;
    }
    if (!ve_->validate_for_model_dim(model_dim_, err)) return false;
    bool over_budget = false;
    if (!ve_->inspect_image_header(bytes, len, width, height, err, &over_budget)) {
      if (over_budget && http_status) *http_status = 413;
      return false;
    }
    return true;
  }
  bool count_image_tokens(int width, int height, int& out_tokens,
                          std::string* err, int* http_status) const override {
    if (http_status) *http_status = 400;
    out_tokens = 0;
    if (!ve_) {
      if (err) *err = "vision projector is not loaded";
      return false;
    }
    if (!ve_->validate_for_model_dim(model_dim_, err)) return false;
    if (width <= 0 || height <= 0) {
      if (err) *err = "image dimensions must be positive";
      return false;
    }
    int lh = 0, lw = 0, bh = 0, bw = 0;
    ve_->plan_grid(width, height, lh, lw, bh, bw);
    out_tokens = lh * (lw + 1) + 2;
    return true;
  }
  bool prepare_images(const std::vector<json::Value>& image_blocks,
                      const std::vector<int32_t>& raw_ids,
                      std::vector<int32_t>& expanded_ids,
                      std::vector<server::ImageAttachment>& out_atts,
                      std::string* err,
                      int* http_status) override {
    return server::prepare_multimodal_images(ve_, model_dim_, image_blocks, raw_ids, expanded_ids, out_atts, err,
                                             http_status);
  }
  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    std::vector<ds41::VlSpan> spans;
    std::string err;
    if (!server::slice_image_attachments(p.images, 0, (int)prompt.size(), model_dim_, spans, &err))
      return server::Finish::Error;
    if (!ds41::validate_vl_spans(spans.empty() ? nullptr : spans.data(), (int)spans.size(), 0, (int)prompt.size(),
                                 model_dim_, &err))
      return server::Finish::Error;
    for (int32_t id : tk_.encode("ok", false, false)) {
      if (!emit(id)) return server::Finish::Cancelled;
    }
    emit(tk_.eos());
    return server::Finish::Stop;
  }

 private:
  const tok::Tokenizer& tk_;
  ds41::VisionEncoder* ve_ = nullptr;
  int model_dim_ = 0;
};

void cpu_rmsnorm(const double* x, const float* w, double* y, int rows, int dim, double eps) {
  for (int r = 0; r < rows; r++) {
    double ss = 0.0;
    for (int d = 0; d < dim; d++) ss += x[(size_t)r * dim + d] * x[(size_t)r * dim + d];
    const double sc = 1.0 / std::sqrt(ss / dim + eps);
    for (int d = 0; d < dim; d++) y[(size_t)r * dim + d] = x[(size_t)r * dim + d] * sc * (double)w[d];
  }
}

void cpu_gemm(const double* x, const float* w, const float* b, double* y, int n, int rows, int cols, bool acc) {
  for (int i = 0; i < n; i++) {
    for (int r = 0; r < rows; r++) {
      double s = acc ? y[(size_t)i * rows + r] : 0.0;
      const float* wr = w + (size_t)r * cols;
      const double* xi = x + (size_t)i * cols;
      for (int k = 0; k < cols; k++) s += xi[k] * (double)wr[k];
      if (b) s += (double)b[r];
      y[(size_t)i * rows + r] = s;
    }
  }
}

struct SynthBlkIdx {
  size_t ln1, qkv_w, qkv_b, out_w, out_b, ln2, gw, uw, dw;
};

struct SynthTensors {
  std::vector<SynthTensor> ts;
  std::vector<SynthBlkIdx> bi;
  size_t i_pw = 0, i_pb = 0, i_pl = 0, i_m1w = 0, i_m1b = 0, i_m2w = 0, i_m2b = 0, i_st = 0, i_en = 0, i_nl = 0;
};

// Build a self-contained synthetic mmproj GGUF with NL ViT layers, a 3x3 pixel-unshuffle Aligner and delimiters, and
// write it to a temp file. Returns the path (caller unlinks); S.ts holds dequantized weights, S.bi the layer indices.
std::string write_synthetic_mmproj(int NL, int D, int H, int I, int P, int R, int PD, SynthTensors& S,
                                   SynthWeightMode weight_mode = SynthWeightMode::BF16) {
  uint64_t seed = 42;
  auto& ts = S.ts;
  auto& bi = S.bi;
  ts.clear();
  bi.clear();
  auto add = [&](const std::string& n, std::vector<uint64_t> ne, bool bf16, float sc) -> size_t {
    if (bf16 && weight_mode == SynthWeightMode::Q8_0) {
      ts.push_back(make_tensor_q8_0(n, ne, seed, sc));
    } else if (bf16 && weight_mode == SynthWeightMode::F16) {
      ts.push_back(make_tensor_f16(n, ne, seed, sc));
    } else if (bf16 && weight_mode == SynthWeightMode::F32) {
      SynthTensor t = make_tensor(n, ne, /*as_bf16=*/false, seed, sc);
      // Parallel mmproj loader converts F32 tensors to BF16 in chunks; mirror that rounding in the CPU reference.
      for (float& v : t.f32) v = bf16_to_f32(f32_to_bf16(v));
      ts.push_back(std::move(t));
    } else {
      ts.push_back(make_tensor(n, ne, bf16, seed, sc));
    }
    return ts.size() - 1;
  };
  const uint64_t uD = (uint64_t)D, uI = (uint64_t)I, uP = (uint64_t)P, uPD = (uint64_t)PD;
  S.i_pw = add("v.patch_embd.weight", {uP, uP, 3, uD}, false, 0.08f);
  S.i_pb = add("v.patch_embd.bias", {uD}, false, 0.05f);
  S.i_pl = add("v.post_ln.weight", {uD}, false, 0.5f);
  S.i_m1w = add("mm.1.weight", {uD * (uint64_t)R * R, uPD}, true, 0.06f);
  S.i_m1b = add("mm.1.bias", {uPD}, false, 0.05f);
  S.i_m2w = add("mm.2.weight", {uPD, uPD}, true, 0.06f);
  S.i_m2b = add("mm.2.bias", {uPD}, false, 0.05f);
  S.i_st = add("v.token_embd.img_start", {uPD}, false, 0.2f);
  S.i_en = add("v.token_embd.img_end", {uPD}, false, 0.2f);
  S.i_nl = add("v.image_newline", {uPD}, false, 0.2f);
  bi.resize(NL);
  for (int l = 0; l < NL; l++) {
    std::string p = "v.blk." + std::to_string(l) + ".";
    bi[l].ln1   = add(p + "ln1.weight", {uD}, false, 0.5f);
    bi[l].qkv_w = add(p + "attn_qkv.weight", {uD, 3 * uD}, true, 0.08f);
    bi[l].qkv_b = add(p + "attn_qkv.bias", {3 * uD}, false, 0.05f);
    bi[l].out_w = add(p + "attn_out.weight", {uD, uD}, true, 0.08f);
    bi[l].out_b = add(p + "attn_out.bias", {uD}, false, 0.05f);
    bi[l].ln2   = add(p + "ln2.weight", {uD}, false, 0.5f);
    bi[l].gw    = add(p + "ffn_gate.weight", {uD, uI}, true, 0.08f);
    bi[l].uw    = add(p + "ffn_up.weight", {uD, uI}, true, 0.08f);
    bi[l].dw    = add(p + "ffn_down.weight", {uI, uD}, true, 0.08f);
  }
  auto bump = [&](size_t idx) {
    for (float& v : ts[idx].f32) v += 1.0f;
    memcpy(ts[idx].raw.data(), ts[idx].f32.data(), ts[idx].f32.size() * 4);
  };
  bump(S.i_pl);
  for (int l = 0; l < NL; l++) { bump(bi[l].ln1); bump(bi[l].ln2); }

  // Serialize minimal GGUF v3 file
  std::vector<uint8_t> gguf;
  gguf.insert(gguf.end(), {'G', 'G', 'U', 'F'});
  write_u32(gguf, 3);
  write_u64(gguf, ts.size());
  write_u64(gguf, 9);
  write_kv_u32(gguf, "clip.vision.block_count", NL);
  write_kv_u32(gguf, "clip.vision.embedding_length", D);
  write_kv_u32(gguf, "clip.vision.attention.head_count", H);
  write_kv_u32(gguf, "clip.vision.feed_forward_length", I);
  write_kv_u32(gguf, "clip.vision.patch_size", P);
  write_kv_u32(gguf, "clip.vision.projection_dim", PD);
  write_kv_u32(gguf, "clip.vision.projector.scale_factor", R);
  write_kv_u32(gguf, "clip.vision.image_min_pixels", 7056);
  write_kv_f32(gguf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);

  uint64_t data_off = 0;
  std::vector<uint64_t> offs(ts.size());
  for (size_t i = 0; i < ts.size(); i++) {
    data_off = (data_off + 31) & ~31ull;
    offs[i] = data_off;
    write_str(gguf, ts[i].name);
    write_u32(gguf, (uint32_t)ts[i].ne.size());
    for (uint64_t d0 : ts[i].ne) write_u64(gguf, d0);
    write_u32(gguf, ts[i].gtype);
    write_u64(gguf, offs[i]);
    data_off += ts[i].raw.size();
  }
  while (gguf.size() % 32 != 0) gguf.push_back(0);
  const size_t base = gguf.size();
  gguf.resize(base + (size_t)data_off, 0);
  for (size_t i = 0; i < ts.size(); i++) {
    memcpy(gguf.data() + base + (size_t)offs[i], ts[i].raw.data(), ts[i].raw.size());
  }

  char tmpl[] = "/tmp/macseek_test_mmproj_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  close(fd);
  std::string tmp_gguf = std::string(tmpl) + ".gguf";
  unlink(tmpl);
  {
    std::ofstream out(tmp_gguf, std::ios::binary);
    out.write((const char*)gguf.data(), (std::streamsize)gguf.size());
  }
  return tmp_gguf;
}

// Self-contained Metal 4 ViT + 3x3 Aligner parity check for an NL-layer synthetic mmproj vs an independent CPU FP64
// reference. When explicit_vh/explicit_vw > 0, uses deterministic synthetic patches of that exact grid size so partial
// K-tile and Q-tile boundaries (N % 64 in 1..32, 33..63, and 0) are directly exercised; otherwise decodes a 120x80 PNG.
void run_synthetic_parity(int NL, int explicit_vh = 0, int explicit_vw = 0,
                          SynthWeightMode weight_mode = SynthWeightMode::BF16) {
  constexpr int D = 128, H = 2, HD = 64, RD = 32, I = 256, P = 14, R = 3, PD = 256;
  constexpr int kPatchDim = 3 * P * P;
  SynthTensors S;
  const std::string tmp_gguf = write_synthetic_mmproj(NL, D, H, I, P, R, PD, S, weight_mode);
  const auto& ts = S.ts;
  const auto& bi = S.bi;
  const size_t i_pw = S.i_pw, i_pb = S.i_pb, i_pl = S.i_pl, i_m1w = S.i_m1w, i_m1b = S.i_m1b, i_m2w = S.i_m2w,
               i_m2b = S.i_m2b, i_st = S.i_st, i_en = S.i_en;
  std::string err;
  auto ve = ds41::VisionEncoder::load(tmp_gguf, &err, false);
  unlink(tmp_gguf.c_str());
  CHECK(ve && err.empty());

  std::vector<float> patches;
  int vh = 0, vw = 0, lh = 0, lw = 0;
  if (explicit_vh > 0 && explicit_vw > 0) {
    vh = explicit_vh;
    vw = explicit_vw;
    lh = (vh + R - 1) / R;
    lw = (vw + R - 1) / R;
    patches.resize((size_t)vh * vw * kPatchDim);
    uint64_t pseed = 1337ull ^ ((uint64_t)vh << 16) ^ (uint64_t)vw;
    for (float& v : patches) {
      pseed = pseed * 6364136223846793005ull + 1442695040888963407ull;
      v = ((float)(int32_t)(pseed >> 32) / 2147483648.0f);
    }
  } else {
    auto png = make_test_png(120, 80);
    CHECK(ve->decode_to_patches(png.data(), png.size(), patches, vh, vw, lh, lw, &err));
  }
  CHECK(vh > 0 && vw > 0 && lh > 0 && lw > 0);

  ds41::EncodedImageSpan span;
  std::vector<float> gpu_raw;
  ve->encode_patches(patches.data(), vh, vw, lh, lw, span, &gpu_raw);

  // Independent CPU FP64 reference
  const int N = vh * vw, M = lh * lw;
  std::vector<double> pat64(patches.begin(), patches.end());
  std::vector<double> x((size_t)N * D), xn((size_t)N * D), qkv((size_t)N * 3 * D);
  cpu_gemm(pat64.data(), ts[i_pw].f32.data(), ts[i_pb].f32.data(), x.data(), N, D, kPatchDim, false);

  std::vector<double> cos_t((size_t)N * RD), sin_t((size_t)N * RD);
  for (int ih = 0; ih < vh; ih++) {
    for (int iw = 0; iw < vw; iw++) {
      const int idx = ih * vw + iw;
      for (int k = 0; k < RD / 2; k++) {
        double inv = 1.0 / std::pow(10000.0, (double)(2 * k) / (double)RD);
        cos_t[(size_t)idx * RD + k]          = std::cos(ih * inv);
        sin_t[(size_t)idx * RD + k]          = std::sin(ih * inv);
        cos_t[(size_t)idx * RD + RD / 2 + k] = std::cos(iw * inv);
        sin_t[(size_t)idx * RD + RD / 2 + k] = std::sin(iw * inv);
      }
    }
  }

  for (int l = 0; l < NL; l++) {
    cpu_rmsnorm(x.data(), ts[bi[l].ln1].f32.data(), xn.data(), N, D, 1e-6);
    cpu_gemm(xn.data(), ts[bi[l].qkv_w].f32.data(), ts[bi[l].qkv_b].f32.data(), qkv.data(), N, 3 * D, D, false);
    std::vector<double> q((size_t)H * N * HD), k((size_t)H * N * HD), v((size_t)H * N * HD), ao((size_t)N * D);
    for (int i = 0; i < N; i++) {
      for (int h = 0; h < H; h++) {
        const double* qr = qkv.data() + (size_t)i * 3 * D + h * HD;
        const double* kr = qkv.data() + (size_t)i * 3 * D + D + h * HD;
        const double* vr = qkv.data() + (size_t)i * 3 * D + 2 * D + h * HD;
        double* qd = q.data() + ((size_t)h * N + i) * HD;
        double* kd = k.data() + ((size_t)h * N + i) * HD;
        double* vd = v.data() + ((size_t)h * N + i) * HD;
        for (int c = 0; c < RD; c++) {
          double cs = cos_t[(size_t)i * RD + c], sn = sin_t[(size_t)i * RD + c];
          qd[c]      = qr[c] * cs - qr[c + RD] * sn;
          qd[c + RD] = qr[c + RD] * cs + qr[c] * sn;
          kd[c]      = kr[c] * cs - kr[c + RD] * sn;
          kd[c + RD] = kr[c + RD] * cs + kr[c] * sn;
        }
        for (int c = 0; c < HD; c++) vd[c] = vr[c];
      }
    }
    const double ascale = 1.0 / std::sqrt((double)HD);
    for (int h = 0; h < H; h++) {
      for (int qi = 0; qi < N; qi++) {
        std::vector<double> sc(N);
        double mx = -INFINITY;
        for (int ki = 0; ki < N; ki++) {
          double dot = 0.0;
          for (int c = 0; c < HD; c++)
            dot += q[((size_t)h * N + qi) * HD + c] * k[((size_t)h * N + ki) * HD + c];
          sc[ki] = dot * ascale;
          mx = std::max(mx, sc[ki]);
        }
        double sm = 0.0;
        for (int ki = 0; ki < N; ki++) { sc[ki] = std::exp(sc[ki] - mx); sm += sc[ki]; }
        for (int c = 0; c < HD; c++) {
          double acc = 0.0;
          for (int ki = 0; ki < N; ki++) acc += (sc[ki] / sm) * v[((size_t)h * N + ki) * HD + c];
          ao[(size_t)qi * D + h * HD + c] = acc;
        }
      }
    }
    cpu_gemm(ao.data(), ts[bi[l].out_w].f32.data(), ts[bi[l].out_b].f32.data(), x.data(), N, D, D, true);
    cpu_rmsnorm(x.data(), ts[bi[l].ln2].f32.data(), xn.data(), N, D, 1e-6);
    std::vector<double> g((size_t)N * I), u((size_t)N * I);
    cpu_gemm(xn.data(), ts[bi[l].gw].f32.data(), nullptr, g.data(), N, I, D, false);
    cpu_gemm(xn.data(), ts[bi[l].uw].f32.data(), nullptr, u.data(), N, I, D, false);
    for (size_t idx = 0; idx < g.size(); idx++) g[idx] = (g[idx] / (1.0 + std::exp(-g[idx]))) * u[idx];
    cpu_gemm(g.data(), ts[bi[l].dw].f32.data(), nullptr, x.data(), N, D, I, true);
  }
  cpu_rmsnorm(x.data(), ts[i_pl].f32.data(), xn.data(), N, D, 1e-6);
  std::vector<double> unf((size_t)M * D * R * R, 0.0);
  for (int oh = 0; oh < lh; oh++) {
    for (int ow = 0; ow < lw; ow++) {
      double* dst = unf.data() + (size_t)(oh * lw + ow) * D * R * R;
      for (int dy = 0; dy < R; dy++) {
        int ih = oh * R + dy;
        if (ih >= vh) continue;
        for (int dx = 0; dx < R; dx++) {
          int iw = ow * R + dx;
          if (iw >= vw) continue;
          for (int c = 0; c < D; c++) dst[c * R * R + dy * R + dx] = xn[(size_t)(ih * vw + iw) * D + c];
        }
      }
    }
  }
  std::vector<double> h1((size_t)M * PD), ref_al((size_t)M * PD);
  cpu_gemm(unf.data(), ts[i_m1w].f32.data(), ts[i_m1b].f32.data(), h1.data(), M, PD, D * R * R, false);
  for (double& v : h1) v = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
  cpu_gemm(h1.data(), ts[i_m2w].f32.data(), ts[i_m2b].f32.data(), ref_al.data(), M, PD, PD, false);

  CHECK(gpu_raw.size() == ref_al.size());
  double dot = 0, na = 0, nb = 0, max_err = 0, max_mag = 0;
  for (size_t i = 0; i < ref_al.size(); i++) {
    double a = gpu_raw[i], b = ref_al[i];
    dot += a * b; na += a * a; nb += b * b;
    max_err = std::max(max_err, std::fabs(a - b));
    max_mag = std::max(max_mag, std::fabs(b));
  }
  double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
  printf("test_vision: Synthetic %d-layer Metal 4 ViT+Aligner vs FP64 ref (N=%d, M=%d): cos=%.8f max_err=%.2e rel=%.2e\n",
         NL, N, M, cos_sim, max_err, max_err / std::max(1.0, max_mag));
  CHECK(cos_sim > 0.999999);
  CHECK(max_err / std::max(1.0, max_mag) < 1e-5);
  CHECK(span.n_tokens == lh * (lw + 1) + 2);
  CHECK(std::fabs(span.embeds[0] - bf16_to_f32(f32_to_bf16(ts[i_st].f32[0]))) < 1e-6f);
  CHECK(std::fabs(span.embeds[(size_t)(span.n_tokens - 1) * PD] - bf16_to_f32(f32_to_bf16(ts[i_en].f32[0]))) < 1e-6f);
}

inline double ref_bicubic_weight(double x) {
  x = std::fabs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

struct RefCoeffs {
  int ksize = 0;
  std::vector<int> bounds;
  std::vector<float> kk;
};

RefCoeffs ref_make_bicubic_coeffs(int in_size, int out_size) {
  RefCoeffs c;
  const double scale = (double)in_size / (double)out_size;
  const double filterscale = std::max(1.0, scale);
  const double support = 2.0 * filterscale;
  c.ksize = (int)std::ceil(support) * 2 + 1;
  c.bounds.resize((size_t)out_size * 2);
  c.kk.assign((size_t)out_size * c.ksize, 0.f);
  const double ss = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; xx++) {
    double center = (xx + 0.5) * scale;
    int xmin = std::max(0, (int)(center - support + 0.5));
    int xmax = std::min(in_size, (int)(center + support + 0.5));
    int cnt = std::max(0, xmax - xmin);
    double wsum = 0.0;
    float* k = c.kk.data() + (size_t)xx * c.ksize;
    for (int x = 0; x < cnt; x++) {
      double w = ref_bicubic_weight((x + xmin - center + 0.5) * ss);
      k[x] = (float)w;
      wsum += w;
    }
    if (wsum != 0.0) {
      for (int x = 0; x < cnt; x++) k[x] = (float)(k[x] / wsum);
    }
    c.bounds[xx * 2 + 0] = xmin;
    c.bounds[xx * 2 + 1] = cnt;
  }
  return c;
}

void resize_rgb_bicubic_scalar_ref(const uint8_t* src, int in_w, int in_h, uint8_t* dst, int out_w, int out_h) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (in_w == out_w && in_h == out_h) {
    memcpy(dst, src, (size_t)in_w * (size_t)in_h * 3);
    return;
  }
  RefCoeffs cx = ref_make_bicubic_coeffs(in_w, out_w);
  RefCoeffs cy = ref_make_bicubic_coeffs(in_h, out_h);
  std::vector<uint8_t> horiz((size_t)in_h * (size_t)out_w * 3);
  for (int y = 0; y < in_h; y++) {
    const uint8_t* srow = src + (size_t)y * (size_t)in_w * 3;
    uint8_t* drow = horiz.data() + (size_t)y * (size_t)out_w * 3;
    for (int xx = 0; xx < out_w; xx++) {
      const int xmin = cx.bounds[xx * 2 + 0];
      const int cnt = cx.bounds[xx * 2 + 1];
      const float* k = cx.kk.data() + (size_t)xx * cx.ksize;
      float r = 0.f, g = 0.f, b = 0.f;
      for (int i = 0; i < cnt; i++) {
        const uint8_t* p = srow + (size_t)(xmin + i) * 3;
        const float w = k[i];
        r += w * (float)p[0];
        g += w * (float)p[1];
        b += w * (float)p[2];
      }
      drow[xx * 3 + 0] = (uint8_t)std::clamp((int)std::floor(r + 0.5f), 0, 255);
      drow[xx * 3 + 1] = (uint8_t)std::clamp((int)std::floor(g + 0.5f), 0, 255);
      drow[xx * 3 + 2] = (uint8_t)std::clamp((int)std::floor(b + 0.5f), 0, 255);
    }
  }
  for (int yy = 0; yy < out_h; yy++) {
    const int ymin = cy.bounds[yy * 2 + 0];
    const int cnt = cy.bounds[yy * 2 + 1];
    const float* k = cy.kk.data() + (size_t)yy * cy.ksize;
    uint8_t* drow = dst + (size_t)yy * (size_t)out_w * 3;
    for (int xx = 0; xx < out_w * 3; xx++) {
      float acc = 0.f;
      for (int i = 0; i < cnt; i++) {
        acc += k[i] * (float)horiz[((size_t)(ymin + i) * (size_t)out_w * 3) + (size_t)xx];
      }
      drow[xx] = (uint8_t)std::clamp((int)std::floor(acc + 0.5f), 0, 255);
    }
  }
}

void run_bicubic_resize_parity_tests() {
  struct Case {
    const char* name;
    int in_w, in_h, out_w, out_h;
  };
  const Case cases[] = {
      {"1x1_identity", 1, 1, 1, 1},
      {"1x1_upscale", 1, 1, 5, 7},
      {"downscale_to_1x1", 5, 7, 1, 1},
      {"narrow_w1", 17, 13, 1, 9},
      {"narrow_w2", 17, 13, 2, 7},
      {"narrow_w3", 17, 13, 3, 11},
      {"non_multiple_5x7", 31, 29, 5, 7},
      {"non_multiple_13x11", 64, 48, 13, 11},
      {"non_multiple_53x41", 127, 95, 53, 41},
      {"identity_64x48", 64, 48, 64, 48},
      {"upscale_small", 17, 13, 65, 49},
      {"upscale_parallel", 120, 80, 400, 300},
      {"1080p_downscale", 1920, 1080, 1708, 961},
      {"4k_downscale", 3840, 2160, 1708, 961},
  };
  for (const auto& tc : cases) {
    const size_t in_bytes = (size_t)tc.in_w * (size_t)tc.in_h * 3;
    const size_t out_bytes = (size_t)tc.out_w * (size_t)tc.out_h * 3;
    std::vector<uint8_t> src(in_bytes);
    uint64_t s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)tc.in_w << 32) ^ (uint64_t)tc.in_h;
    for (size_t i = 0; i < in_bytes; i++) {
      s = s * 6364136223846793005ull + 1442695040888963407ull;
      src[i] = (uint8_t)(s >> 56);
    }
    std::vector<uint8_t> ref(out_bytes, 0xA5);
    std::vector<uint8_t> opt(out_bytes, 0x5A);
    resize_rgb_bicubic_scalar_ref(src.data(), tc.in_w, tc.in_h, ref.data(), tc.out_w, tc.out_h);
    ds41::resize_rgb_bicubic(src.data(), tc.in_w, tc.in_h, opt.data(), tc.out_w, tc.out_h);
    int max_diff = 0;
    for (size_t i = 0; i < out_bytes; i++) {
      int d = std::abs((int)ref[i] - (int)opt[i]);
      if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff == 0);
  }
  printf("test_vision: Bicubic resize SIMD+GCD parity vs scalar reference (14 cases, up to 4K, max_diff=0) OK\n");
}


}  // namespace

int main() {
  // 0. CPU bicubic resize exact pixel parity (max_diff == 0) across edge cases, upscaling, 1080p, and 4K
  run_bicubic_resize_parity_tests();

  auto& d = Device::get();

  // 1. Metal VL kernels (arch_vl_embed, arch_engram_gate vl_mask, arch_router_topk_vl)
  {
    const int N = 5;
    Buffer h = d.alloc((size_t)N * 4 * 5120 * 4, "test.h", true);
    Buffer vl_emb = d.alloc(2 * 5120 * 4, "test.vlemb", true);
    Buffer vl_pos = d.alloc(2 * 4, "test.vlpos", true);
    float* hp = (float*)h.cpu();
    for (int i = 0; i < N * 4 * 5120; i++) hp[i] = 1.0f;
    float* ve = (float*)vl_emb.cpu();
    for (int j = 0; j < 5120; j++) { ve[j] = 3.5f; ve[5120 + j] = -2.25f; }
    int32_t* vp = (int32_t*)vl_pos.cpu();
    vp[0] = 1; vp[1] = 3;

    Enc e;
    arch::encode_vl_embed(e, h, vl_emb, vl_pos, 2, 4);
    e.wait();
    for (int t = 0; t < N; t++) {
      float exp = (t == 1) ? 3.5f : (t == 3) ? -2.25f : 1.0f;
      for (int c = 0; c < 4; c++) {
        CHECK(std::fabs(hp[(t * 4 + c) * 5120 + 0] - exp) < 1e-6f);
        CHECK(std::fabs(hp[(t * 4 + c) * 5120 + 5119] - exp) < 1e-6f);
      }
    }

    Buffer kv = d.alloc((size_t)N * 25600 * 4, "test.ekv", true);
    Buffer w = d.alloc(4 * 5120 * 4, "test.ew", true);
    Buffer gate_out = d.alloc((size_t)N * 4 * 4, "test.egate", true);
    Buffer vmask = d.alloc(N, "test.vmask", true);
    for (int i = 0; i < N * 25600; i++) ((float*)kv.cpu())[i] = 0.5f;
    for (int i = 0; i < 4 * 5120; i++) ((float*)w.cpu())[i] = 1.0f;
    uint8_t* vm = (uint8_t*)vmask.cpu();
    memset(vm, 0, N);
    vm[1] = 1; vm[3] = 1;
    arch::Scratch sc = arch::Scratch::create(16, 4);
    Enc e2;
    arch::encode_engram_gate(e2, h, kv, w, N, sc, gate_out, vmask);
    e2.wait();
    CHECK(((float*)gate_out.cpu())[1 * 4 + 0] == 0.0f);
    CHECK(((float*)gate_out.cpu())[3 * 4 + 2] == 0.0f);
    CHECK(((float*)gate_out.cpu())[0 * 4 + 0] > 0.0f);
    CHECK(std::fabs(hp[(1 * 4 + 0) * 5120 + 17] - 3.5f) < 1e-6f);
    CHECK(std::fabs(hp[(3 * 4 + 3) * 5120 + 99] - (-2.25f)) < 1e-6f);
    CHECK(hp[(0 * 4 + 0) * 5120 + 0] > 1.01f);

    Buffer rlog = d.alloc((size_t)N * 384 * 4, "test.rlog", true);
    Buffer bias = d.alloc(384 * 4, "test.bias", true);
    Buffer bias_vl = d.alloc(384 * 4, "test.bias_vl", true);
    Buffer rids = d.alloc((size_t)N * 6 * 4, "test.rids", true);
    Buffer rw = d.alloc((size_t)N * 6 * 4, "test.rw", true);
    memset(rlog.cpu(), 0, (size_t)N * 384 * 4);
    for (int x = 0; x < 384; x++) {
      ((float*)bias.cpu())[x] = (x == 10) ? 100.0f : 0.0f;
      ((float*)bias_vl.cpu())[x] = (x == 250) ? 100.0f : 0.0f;
    }
    Enc e3;
    arch::encode_router_topk_vl(e3, rlog, bias, bias_vl, vmask, rids, rw, N);
    e3.wait();
    const int* ids = (const int*)rids.cpu();
    CHECK(ids[0 * 6 + 0] == 10);
    CHECK(ids[1 * 6 + 0] == 250);
    CHECK(ids[2 * 6 + 0] == 10);
    CHECK(ids[3 * 6 + 0] == 250);

    d.release(h); d.release(vl_emb); d.release(vl_pos);
    d.release(kv); d.release(w); d.release(gate_out); d.release(vmask);
    d.release(rlog); d.release(bias); d.release(bias_vl); d.release(rids); d.release(rw);
    printf("test_vision: Metal VL kernels (arch_vl_embed, arch_engram_gate vl_mask, arch_router_topk_vl) OK\n");
  }

  // 2. Self-contained synthetic Metal 4 ViT + 3x3 Aligner parity vs CPU FP64 reference at 2 and 32 layers
  //    (runs on any machine; 32 layers exercises the full-depth layer loop and weight arena offsets)
  run_synthetic_parity(2);
  run_synthetic_parity(32);
  // Partial K-tile / Q-tile boundary parity cases for vis_flash_attn paired-lane SIMD softmax masking:
  //   N=15  (3x5):  single partial tile, N%64=15 in 1..32 (half_c=1 fully masked), partial Q-tile
  //   N=80  (8x10): 2 tiles (64+16), final K-tile in 1..32, partial Q-tile
  //   N=110 (10x11): 2 tiles (64+46), final K-tile in 33..63, partial Q-tile
  //   N=128 (8x16): 2 exact full tiles (64+64), verifies loop-end barrier guard at k0+64 == N
  run_synthetic_parity(2, 3, 5);
  run_synthetic_parity(2, 8, 10);
  run_synthetic_parity(2, 10, 11);
  run_synthetic_parity(2, 8, 16);
  // Q8_0, F16, and F32 mmproj linear weights, matching quantized, FP16, and FP32 projectors.
  run_synthetic_parity(2, 0, 0, SynthWeightMode::Q8_0);
  run_synthetic_parity(32, 0, 0, SynthWeightMode::Q8_0);
  run_synthetic_parity(2, 0, 0, SynthWeightMode::F16);
  // F32 mmproj linear weights (mm.1.weight has 294,912 elements, exercising chunked F32->BF16 streaming).
  run_synthetic_parity(2, 0, 0, SynthWeightMode::F32);

  // 2a. Synthetic 2-layer encoder reused by the grid/LRU/security/HTTP-guard tests below
  {
    constexpr int P = 14, PD = 256;
    SynthTensors S;
    const std::string tmp_gguf = write_synthetic_mmproj(2, 128, 2, 256, P, 3, PD, S);
    std::string err;
    auto ve = ds41::VisionEncoder::load(tmp_gguf, &err, false);
    auto ve_bad_attach = ds41::VisionEncoder::load(tmp_gguf, &err, false);
    auto ve_good_attach = ds41::VisionEncoder::load(tmp_gguf, &err, false);
    unlink(tmp_gguf.c_str());
    CHECK(ve && ve_bad_attach && ve_good_attach && err.empty());

    auto png = make_test_png(120, 80);

    // 2b. Grid planner aspect-ratio & resolution boundary invariants + LRU cache + JSON security guards
    const std::pair<int, int> dims[] = {{64, 64}, {600, 400}, {1920, 1080}, {3840, 2160}, {7680, 4320}, {2400, 180}, {180, 2400}};
    for (auto [iw, ih] : dims) {
      int glh = 0, glw = 0, gbh = 0, gbw = 0;
      ve->plan_grid(iw, ih, glh, glw, gbh, gbw);
      const int ntok = glh * (glw + 1) + 2;
      CHECK(gbh >= P && gbw >= P && gbh % P == 0 && gbw % P == 0);
      CHECK(glh >= 1 && glw >= 1 && ntok <= ve->max_image_tokens());
    }
    auto sp1 = ve->encode_image_bytes(png.data(), png.size(), &err);
    auto sp2 = ve->encode_image_bytes(png.data(), png.size(), &err);
    CHECK(sp1 && sp1 == sp2);  // exact LRU pointer hit
    auto png_other = make_test_png(96, 96);
    auto sp3 = ve->encode_image_bytes(png_other.data(), png_other.size(), &err);
    CHECK(sp3 && sp3 != sp1);

    // HTTP mode security: reject remote http:// and local file paths when allow_local_file == false
    json::Value jb_http, jb_file;
    CHECK(json::parse(R"({"type":"image_url","image_url":{"url":"http://example.com/a.png"}})", jb_http, &err));
    CHECK(!ve->encode_json_block(jb_http, /*allow_local_file=*/false, &err));
    CHECK(json::parse(R"({"type":"image_url","image_url":{"url":"/etc/hosts"}})", jb_file, &err));
    CHECK(!ve->encode_json_block(jb_file, /*allow_local_file=*/false, &err));

    // Multimodal chat::format_request extraction + raw placeholder injection guard
    json::Value req_ok, req_inj;
    std::string prompt_out;
    std::vector<json::Value> extracted_imgs;
    CHECK(json::parse(R"({
      "messages": [{
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
          {"type": "text", "text": "Compare these two screens."},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}
        ]
      }]
    })", req_ok, &err));
    CHECK(chat::format_request(req_ok, prompt_out, &err, nullptr, &extracted_imgs));
    CHECK(extracted_imgs.size() == 2);

    // Raw <｜deepseek_image｜> inside plain text must be rejected to prevent placeholder desync
    CHECK(json::parse(R"({
      "messages": [{"role": "user", "content": [{"type": "text", "text": "inject <｜deepseek_image｜> token"}]}]
    })", req_inj, &err));
    CHECK(!chat::format_request(req_inj, prompt_out, &err, nullptr, &extracted_imgs));
    printf("test_vision: Grid aspect bounds, LRU cache, HTTP security guards, and multimodal chat template OK\n");

    // 2c. Regression tests: projector width validation, embedding buffer-bounds checks, pre-decode image memory caps,
    //     and end-to-end HTTP 4xx rejection paths
    {
      // (1) Projector width mismatch rejected at model attachment and request prep
      err.clear();
      CHECK(!ve->validate_for_model_dim(5120, &err) && !err.empty());
      err.clear();
      CHECK(ve->validate_for_model_dim(PD, &err) && err.empty());

      std::unique_ptr<ds41::VisionEncoder> attached;
      err.clear();
      CHECK(!ds41::attach_vision_projector(attached, std::move(ve_bad_attach), 5120, &err) && !attached && !err.empty());
      err.clear();
      CHECK(ds41::attach_vision_projector(attached, std::move(ve_good_attach), PD, &err) && attached &&
            attached->proj_dim() == PD);
      attached.reset();

      // (2) Buffer-length bounds checked before slicing (server::slice_image_attachments) and copying (ds41::validate_vl_spans)
      std::vector<float> valid_buf((size_t)4 * PD, 0.25f);
      server::ImageAttachment att_ok;
      att_ok.start = 2;
      att_ok.n_tokens = 4;
      att_ok.embeds = valid_buf.data();
      att_ok.embeds_len = valid_buf.size();
      std::vector<ds41::VlSpan> sliced;
      CHECK(server::slice_image_attachments({att_ok}, /*seg_off=*/3, /*seg_len=*/5, PD, sliced, &err));
      CHECK(sliced.size() == 1 && sliced[0].start == 0 && sliced[0].len == 3 &&
            sliced[0].embeds == valid_buf.data() + PD && sliced[0].embeds_len == (size_t)3 * PD);
      CHECK(ds41::validate_vl_spans(sliced.data(), (int)sliced.size(), /*chunk_offset=*/0, /*chunk_n=*/5, PD, &err));

      server::ImageAttachment att_short = att_ok;
      att_short.embeds_len = valid_buf.size() - 1;  // 1 float short of n_tokens * PD
      err.clear();
      CHECK(!server::slice_image_attachments({att_short}, 0, 8, PD, sliced, &err) && !err.empty());

      server::ImageAttachment att_null = att_ok;
      att_null.embeds = nullptr;
      err.clear();
      CHECK(!server::slice_image_attachments({att_null}, 0, 8, PD, sliced, &err) && !err.empty());

      server::ImageAttachment att_overlap = att_ok;
      att_overlap.start = 5;  // overlaps [2, 6)
      err.clear();
      CHECK(!server::slice_image_attachments({att_ok, att_overlap}, 0, 12, PD, sliced, &err) && !err.empty());

      ds41::VlSpan bad_span{1, 3, valid_buf.data(), (size_t)3 * 5120 - 1};
      err.clear();
      CHECK(!ds41::validate_vl_spans(&bad_span, 1, 0, 8, 5120, &err) && !err.empty());
      ds41::VlSpan null_span{1, 2, nullptr, (size_t)2 * 5120};
      err.clear();
      CHECK(!ds41::validate_vl_spans(&null_span, 1, 0, 8, 5120, &err) && !err.empty());

      // Signed 32-bit span overflow bounds + null/negative span counts (must return false cleanly, never abort)
      server::ImageAttachment att_ovf = att_ok;
      att_ovf.start = INT_MAX - 1;
      att_ovf.n_tokens = 4;
      err.clear();
      CHECK(!server::slice_image_attachments({att_ovf}, 0, 8, PD, sliced, &err) && !err.empty());
      err.clear();
      CHECK(!server::slice_image_attachments({att_ok}, INT_MAX - 2, 5, PD, sliced, &err) && !err.empty());

      ds41::VlSpan ovf_span{INT_MAX - 1, 4, valid_buf.data(), valid_buf.size()};
      err.clear();
      CHECK(!ds41::validate_vl_spans(&ovf_span, 1, 0, 8, PD, &err) && !err.empty());
      ds41::VlSpan valid_span{0, 4, valid_buf.data(), valid_buf.size()};
      err.clear();
      CHECK(!ds41::validate_vl_spans(&valid_span, 1, INT_MAX - 2, 5, PD, &err) && !err.empty());
      err.clear();
      CHECK(!ds41::validate_vl_spans(nullptr, 1, 0, 8, PD, &err) && !err.empty());
      err.clear();
      CHECK(!ds41::validate_vl_spans(nullptr, -1, 0, 8, PD, &err) && !err.empty());

      // (3) Pre-decode decompression-bomb rejection (PNG/JPEG/WebP/BMP oversized headers rejected before pixel allocation)
      const auto bomb_png = make_png_header_bomb(20000, 20000);
      CHECK(bomb_png.size() < 128);
      int hdr_w = 0, hdr_h = 0;
      bool over_budget = false;
      err.clear();
      CHECK(!ve->inspect_image_header(bomb_png.data(), bomb_png.size(), hdr_w, hdr_h, &err, &over_budget));
      CHECK(over_budget && !err.empty());

      std::vector<float> bomb_patches;
      int bvh = 0, bvw = 0, blh = 0, blw = 0;
      over_budget = false;
      err.clear();
      CHECK(!ve->decode_to_patches(bomb_png.data(), bomb_png.size(), bomb_patches, bvh, bvw, blh, blw, &err,
                                   &over_budget));
      CHECK(over_budget && bomb_patches.empty() && !err.empty());

      {
        const std::vector<std::vector<uint8_t>> extra_bombs = {
            make_jpeg_header_bomb(20000, 20000),
            make_webp_vp8x_header_bomb(20000, 20000),
            make_bmp_header_bomb(20000, 20000),
            make_bmp_header_bomb(20000, -20000),
            make_bmp_header_bomb(100, INT32_MIN),
        };
        for (const auto& bomb : extra_bombs) {
          hdr_w = 0;
          hdr_h = 0;
          over_budget = false;
          err.clear();
          CHECK(!ve->inspect_image_header(bomb.data(), bomb.size(), hdr_w, hdr_h, &err, &over_budget));
          CHECK(over_budget && !err.empty());
          bomb_patches.clear();
          over_budget = false;
          err.clear();
          CHECK(!ve->decode_to_patches(bomb.data(), bomb.size(), bomb_patches, bvh, bvw, blh, blw, &err, &over_budget));
          CHECK(over_budget && bomb_patches.empty() && !err.empty());
        }

        // Valid top-down BMP (negative biHeight) and valid 4x4 WebP must remain accepted.
        const auto td_bmp = make_valid_top_down_bmp(8, 6);
        over_budget = false;
        err.clear();
        CHECK(ve->inspect_image_header(td_bmp.data(), td_bmp.size(), hdr_w, hdr_h, &err, &over_budget));
        CHECK(!over_budget && hdr_w == 8 && hdr_h == 6);
        CHECK(ve->decode_to_patches(td_bmp.data(), td_bmp.size(), bomb_patches, bvh, bvw, blh, blw, &err, &over_budget));
        CHECK(!over_budget && !bomb_patches.empty());

        const auto webp_ok = make_test_webp_4x4();
        over_budget = false;
        err.clear();
        CHECK(ve->inspect_image_header(webp_ok.data(), webp_ok.size(), hdr_w, hdr_h, &err, &over_budget));
        CHECK(!over_budget && hdr_w == 4 && hdr_h == 4);
        CHECK(ve->decode_to_patches(webp_ok.data(), webp_ok.size(), bomb_patches, bvh, bvw, blh, blw, &err, &over_budget));
        CHECK(!over_budget && !bomb_patches.empty());
      }

      // VisionLimits::from_env() must clamp int64_t values to [min, INT_MAX] before narrowing to int.
      {
        const char* prev_imgs = getenv("MACSEEK_VISION_MAX_IMAGES");
        const char* prev_edge = getenv("MACSEEK_VISION_MAX_EDGE");
        const std::string saved_imgs = prev_imgs ? prev_imgs : "";
        const std::string saved_edge = prev_edge ? prev_edge : "";
        const bool had_imgs = prev_imgs != nullptr;
        const bool had_edge = prev_edge != nullptr;

        setenv("MACSEEK_VISION_MAX_IMAGES", "4294967296", 1);
        setenv("MACSEEK_VISION_MAX_EDGE", "9223372036854775807", 1);
        const ds41::VisionLimits clamped_hi = ds41::VisionLimits::from_env();
        CHECK(clamped_hi.max_images_per_request == INT_MAX);
        CHECK(clamped_hi.max_image_edge == INT_MAX);

        setenv("MACSEEK_VISION_MAX_IMAGES", "0", 1);
        setenv("MACSEEK_VISION_MAX_EDGE", "-100", 1);
        const ds41::VisionLimits clamped_lo = ds41::VisionLimits::from_env();
        CHECK(clamped_lo.max_images_per_request == 1);
        CHECK(clamped_lo.max_image_edge == 64);

        if (had_imgs) setenv("MACSEEK_VISION_MAX_IMAGES", saved_imgs.c_str(), 1);
        else unsetenv("MACSEEK_VISION_MAX_IMAGES");
        if (had_edge) setenv("MACSEEK_VISION_MAX_EDGE", saved_edge.c_str(), 1);
        else unsetenv("MACSEEK_VISION_MAX_EDGE");
      }

      // (4) Real loopback HTTP server POST /v1/chat/completions 200 / 400 / 413 checks
      const ds41::VisionLimits orig_limits = ve->limits();
      auto tk = make_synth_tokenizer();
      TestVisionBackend be(*tk, ve.get(), PD);
      server::ServerConfig scfg;
      scfg.port = 0;
      server::Server srv(*tk, be, scfg);
      CHECK(srv.start(&err));
      const int port = srv.port();
      CHECK(port > 0);

      auto make_chat_body = [](const std::vector<std::string>& urls) {
        json::Value content = json::Value::array();
        for (const auto& u : urls) {
          json::Value blk = json::Value::object(), iu = json::Value::object();
          blk.set("type", json::Value("image_url"));
          iu.set("url", json::Value(u));
          blk.set("image_url", std::move(iu));
          content.push_back(std::move(blk));
        }
        json::Value txt = json::Value::object();
        txt.set("type", json::Value("text"));
        txt.set("text", json::Value("describe"));
        content.push_back(std::move(txt));
        json::Value msg = json::Value::object();
        msg.set("role", json::Value("user"));
        msg.set("content", std::move(content));
        json::Value msgs = json::Value::array();
        msgs.push_back(std::move(msg));
        json::Value rq = json::Value::object();
        rq.set("messages", std::move(msgs));
        rq.set("thinking_mode", json::Value("chat"));
        return rq.dump();
      };

      const auto png_120x80 = make_test_png(120, 80);    // 9,600 px
      const auto png_120x100 = make_test_png(120, 100);  // 12,000 px
      const auto png_320x240 = make_test_png(320, 240);  // 76,800 px
      const std::string url_120x80 = make_data_url(png_120x80);
      const std::string url_120x100 = make_data_url(png_120x100);
      const std::string url_320x240 = make_data_url(png_320x240);
      const std::string url_bomb = make_data_url(bomb_png);

      // Valid in-budget multimodal request -> 200 OK
      HttpResp r_ok = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80}));
      CHECK(r_ok.status == 200);

      // Multi-image pipelined request (4 images, including cached repeat) -> 200 OK, exact span parity vs single-image
      {
        HttpResp r_multi = http_post_json(
            port, "/v1/chat/completions", make_chat_body({url_120x80, url_120x100, url_120x80, url_320x240}));
        CHECK(r_multi.status == 200);

        // Direct prepare_multimodal_images bit-exact parity check vs single-image encode_json_block
        std::vector<json::Value> blocks;
        for (const auto& u : {url_120x80, url_120x100, url_120x80}) {
          json::Value jb;
          CHECK(json::parse(R"({"type":"image_url","image_url":{"url":")" + u + R"("}})", jb, &err));
          blocks.push_back(std::move(jb));
        }
        const std::vector<int32_t> raw_ids = {1, ds41::kImageTokenId, 2, ds41::kImageTokenId, 3, ds41::kImageTokenId, 4};
        std::vector<int32_t> exp_ids;
        std::vector<server::ImageAttachment> atts;
        int st = 0;
        err.clear();
        CHECK(server::prepare_multimodal_images(ve.get(), PD, blocks, raw_ids, exp_ids, atts, &err, &st));
        CHECK(atts.size() == 3);
        CHECK(atts[0].owner == atts[2].owner);  // exact cache hit pointer equality for repeated payload
        CHECK(atts[0].hash_lo == atts[2].hash_lo && atts[0].hash_hi == atts[2].hash_hi);
        CHECK(atts[0].start == 1);
        CHECK(atts[1].start == 1 + atts[0].n_tokens + 1);
        CHECK(atts[2].start == atts[1].start + atts[1].n_tokens + 1);
        CHECK(exp_ids.size() == (size_t)(4 + atts[0].n_tokens + atts[1].n_tokens + atts[2].n_tokens));

        // Deterministic first-error reporting in multi-image request (index 1 malformed, index 2 bomb -> 400 from index 1)
        HttpResp r_first_err = http_post_json(
            port, "/v1/chat/completions",
            make_chat_body({url_120x80, "data:image/png;base64,bm90LWEtcG5n", url_bomb}));
        CHECK(r_first_err.status == 400);
      }

      // 400 MP header bomb -> 413 Payload Too Large (rejected before decoding)
      HttpResp r_bomb = http_post_json(port, "/v1/chat/completions", make_chat_body({url_bomb}));
      CHECK(r_bomb.status == 413 && r_bomb.body.find("exceed vision budget") != std::string::npos);

      // Single-image pixel cap & max edge cap (both PNG and JPEG via ImageIO header properties) -> 413 Payload Too Large
      const auto jpg_320x240 = make_test_jpeg(320, 240);
      const std::string url_jpg_320x240 = "data:image/jpeg;base64," + b64_encode(jpg_320x240.data(), jpg_320x240.size());
      ds41::VisionLimits lim = orig_limits;
      lim.max_image_pixels = 50000;
      ve->set_limits(lim);
      HttpResp r_img_px = http_post_json(port, "/v1/chat/completions", make_chat_body({url_320x240}));
      CHECK(r_img_px.status == 413);
      HttpResp r_jpg_px = http_post_json(port, "/v1/chat/completions", make_chat_body({url_jpg_320x240}));
      CHECK(r_jpg_px.status == 413);

      lim = orig_limits;
      lim.max_image_edge = 200;
      ve->set_limits(lim);
      HttpResp r_edge = http_post_json(port, "/v1/chat/completions", make_chat_body({url_320x240}));
      CHECK(r_edge.status == 413);

      // Per-request image count cap -> 413 Payload Too Large
      lim = orig_limits;
      lim.max_images_per_request = 2;
      ve->set_limits(lim);
      HttpResp r_cnt = http_post_json(port, "/v1/chat/completions",
                                      make_chat_body({url_120x80, url_120x80, url_120x80}));
      CHECK(r_cnt.status == 413 && r_cnt.body.find("too many images") != std::string::npos);

      // Per-request cumulative decoded-pixel cap (each image fits max_image_pixels=15000, sum 21600 > 18000,
      // and cached duplicate 12000 + 12000 = 24000 > 18000) -> 413 Payload Too Large
      lim = orig_limits;
      lim.max_image_pixels = 15000;
      lim.max_request_pixels = 18000;
      ve->set_limits(lim);
      HttpResp r_sum1 = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80, url_120x100}));
      CHECK(r_sum1.status == 413);
      HttpResp r_sum2 = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x100, url_120x100}));
      CHECK(r_sum2.status == 413);

      // Compressed byte cap -> 413 Payload Too Large
      lim = orig_limits;
      lim.max_image_bytes = 32;
      ve->set_limits(lim);
      HttpResp r_bytes = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80}));
      CHECK(r_bytes.status == 413);
      ve->set_limits(orig_limits);

      // Malformed / corrupted image payload -> 400 Bad Request
      HttpResp r_bad = http_post_json(port, "/v1/chat/completions",
                                      make_chat_body({"data:image/png;base64,bm90LWEtcG5n"}));
      CHECK(r_bad.status == 400);

      // Truncated PNG (missing IEND, mid-IDAT cut) and truncated JPEG (missing EOI) -> decode failure + HTTP 400
      {
        // (a) PNG missing trailing 12-byte IEND chunk
        CHECK(png_120x80.size() > 12 && memcmp(png_120x80.data() + png_120x80.size() - 8, "IEND", 4) == 0);
        const std::vector<uint8_t> png_no_iend(png_120x80.begin(), png_120x80.end() - 12);

        // (b) PNG cut midway through its IDAT chunk payload
        size_t idat_cut = 0;
        for (size_t pos = 8; pos + 12 <= png_320x240.size();) {
          const uint32_t clen = ((uint32_t)png_320x240[pos] << 24) | ((uint32_t)png_320x240[pos + 1] << 16) |
                                ((uint32_t)png_320x240[pos + 2] << 8) | (uint32_t)png_320x240[pos + 3];
          if (memcmp(png_320x240.data() + pos + 4, "IDAT", 4) == 0 && clen >= 2) {
            idat_cut = pos + 8 + (size_t)(clen / 2);
            break;
          }
          pos += 12 + (size_t)clen;
        }
        CHECK(idat_cut > 0 && idat_cut < png_320x240.size());
        const std::vector<uint8_t> png_mid_idat(png_320x240.begin(), png_320x240.begin() + (ptrdiff_t)idat_cut);

        // (c) JPEG missing trailing 2-byte EOI marker (0xFF 0xD9)
        CHECK(jpg_320x240.size() > 4 && jpg_320x240[jpg_320x240.size() - 2] == 0xFF &&
              jpg_320x240[jpg_320x240.size() - 1] == 0xD9);
        const std::vector<uint8_t> jpg_no_eoi(jpg_320x240.begin(), jpg_320x240.end() - 2);

        // (d) WebP truncated before RIFF size completes
        const auto webp_4x4 = make_test_webp_4x4();
        CHECK(webp_4x4.size() > 20);
        const std::vector<uint8_t> webp_trunc(webp_4x4.begin(), webp_4x4.end() - 2);

        // (e) GIF missing trailing 0x3B trailer byte
        const auto gif_32 = make_test_gif(32, 32);
        CHECK(gif_32.size() > 14 && gif_32.back() == 0x3B);
        const std::vector<uint8_t> gif_no_trailer(gif_32.begin(), gif_32.end() - 1);

        // (f) BMP truncated inside pixel data
        const auto bmp_32 = make_test_bmp(32, 32);
        CHECK(bmp_32.size() > 70);
        const std::vector<uint8_t> bmp_trunc(bmp_32.begin(), bmp_32.end() - 16);

        struct TruncCase {
          const std::vector<uint8_t>* data;
          const char* mime;
        };
        const TruncCase trunc_cases[] = {
            {&png_no_iend, "image/png"},
            {&png_mid_idat, "image/png"},
            {&jpg_no_eoi, "image/jpeg"},
            {&webp_trunc, "image/webp"},
            {&gif_no_trailer, "image/gif"},
            {&bmp_trunc, "image/bmp"},
        };
        for (const auto& tc : trunc_cases) {
          std::vector<float> tmp_patches;
          int tvh = 0, tvw = 0, tlh = 0, tlw = 0;
          bool ob = false;
          err.clear();
          CHECK(!ve->decode_to_patches(tc.data->data(), tc.data->size(), tmp_patches, tvh, tvw, tlh, tlw, &err, &ob));
          CHECK(!ob && tmp_patches.empty() && !err.empty());
          const std::string url =
              std::string("data:") + tc.mime + ";base64," + b64_encode(tc.data->data(), tc.data->size());
          CHECK(http_post_json(port, "/v1/chat/completions", make_chat_body({url})).status == 400);
        }
      }

      // Disallowed ImageIO UTIs (TIFF, PDF) rejected in inspect_image_header, decode_to_patches, and HTTP 400;
      // allowed formats (BMP, GIF) pass inspect_image_header.
      {
        const auto tiff_img = make_test_tiff(32, 32);
        const auto pdf_img = make_test_pdf(32, 32);
        const auto bmp_img = make_test_bmp(32, 32);
        const auto gif_img = make_test_gif(32, 32);
        int iw = 0, ih = 0;
        bool ob = false;
        err.clear();
        CHECK(!ve->inspect_image_header(tiff_img.data(), tiff_img.size(), iw, ih, &err, &ob));
        CHECK(!ob && !err.empty());
        std::vector<float> tmp_patches;
        int tvh = 0, tvw = 0, tlh = 0, tlw = 0;
        err.clear();
        CHECK(!ve->decode_to_patches(tiff_img.data(), tiff_img.size(), tmp_patches, tvh, tvw, tlh, tlw, &err, &ob));
        CHECK(!ob && tmp_patches.empty() && !err.empty());

        err.clear();
        CHECK(!ve->inspect_image_header(pdf_img.data(), pdf_img.size(), iw, ih, &err, &ob));
        CHECK(!ob && !err.empty());
        err.clear();
        CHECK(!ve->decode_to_patches(pdf_img.data(), pdf_img.size(), tmp_patches, tvh, tvw, tlh, tlw, &err, &ob));
        CHECK(!ob && tmp_patches.empty() && !err.empty());

        const std::string url_tiff = "data:image/tiff;base64," + b64_encode(tiff_img.data(), tiff_img.size());
        const std::string url_pdf = "data:application/pdf;base64," + b64_encode(pdf_img.data(), pdf_img.size());
        CHECK(http_post_json(port, "/v1/chat/completions", make_chat_body({url_tiff})).status == 400);
        CHECK(http_post_json(port, "/v1/chat/completions", make_chat_body({url_pdf})).status == 400);

        CHECK(ve->inspect_image_header(bmp_img.data(), bmp_img.size(), iw, ih, &err, &ob) && iw == 32 && ih == 32);
        CHECK(ve->inspect_image_header(gif_img.data(), gif_img.size(), iw, ih, &err, &ob) && iw == 32 && ih == 32);
        CHECK(ve->decode_to_patches(bmp_img.data(), bmp_img.size(), tmp_patches, tvh, tvw, tlh, tlw, &err, &ob) &&
              !tmp_patches.empty());
        CHECK(ve->decode_to_patches(gif_img.data(), gif_img.size(), tmp_patches, tvh, tvw, tlh, tlw, &err, &ob) &&
              !tmp_patches.empty());
      }

      // Strict base64 validation: reject mid-stream '=', trailing garbage after '=', invalid padding counts,
      // 1-char trailing remainders, and non-zero trailing bits; accept valid unpadded base64; enforce byte cap.
      {
        const std::vector<std::string> bad_b64 = {
            "AA==AAAA",  // mid-stream padding
            "AA=A",      // mid-stream padding
            "AA==!",     // trailing garbage after padding
            "AA==xyz",   // trailing base64 chars after padding
            "AA=",       // invalid padding count (quantum 2, pad 1)
            "AAA==",     // invalid padding count (quantum 3, pad 2)
            "AAAA=",     // extra padding on complete quantum
            "A===",      // >2 padding chars
            "A",         // 1-char trailing remainder
            "AAAAA",     // 1-char trailing remainder after full quantum
            "AB==",      // non-zero trailing bits in 2-char quantum
            "AAB=",      // non-zero trailing bits in 3-char quantum
        };
        for (const auto& bad : bad_b64) {
          json::Value jb;
          CHECK(json::parse(R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + bad + R"("}})", jb,
                            &err));
          bool ob = false;
          err.clear();
          CHECK(!ve->encode_json_block(jb, /*allow_local_file=*/false, &err, &ob));
          CHECK(!ob && !err.empty());
          // /v1/tokenize must reject the exact same malformed base64 with HTTP 400.
          const std::string bad_url = "data:image/png;base64," + bad;
          CHECK(http_post_json(port, "/v1/tokenize", make_chat_body({bad_url})).status == 400);
        }

        // Real full valid PNG (120x80) through VisionEncoder::inspect_image_header and /v1/tokenize (return_tokens=true)
        // must match /v1/chat/completions prompt_tokens and expand tokens.size() == count.
        {
          int rw = 0, rh = 0;
          bool ob = false;
          err.clear();
          CHECK(ve->inspect_image_header(png_120x80.data(), png_120x80.size(), rw, rh, &err, &ob));
          CHECK(!ob && rw == 120 && rh == 80);

          json::Value tok_req;
          CHECK(json::parse(make_chat_body({url_120x80}), tok_req, &err));
          tok_req.set("return_tokens", json::Value(true));
          HttpResp r_tok = http_post_json(port, "/v1/tokenize", tok_req.dump());
          CHECK(r_tok.status == 200);
          json::Value j_tok;
          CHECK(json::parse(r_tok.body, j_tok, &err));
          int exp_lh = 0, exp_lw = 0, exp_bh = 0, exp_bw = 0;
          ve->plan_grid(120, 80, exp_lh, exp_lw, exp_bh, exp_bw);
          const long long exp_img_toks = (long long)(exp_lh * (exp_lw + 1) + 2);
          CHECK(j_tok["image_tokens"].as_int() == exp_img_toks);
          CHECK(j_tok["tokens"].is_array() && j_tok["tokens"].size() == (size_t)j_tok["count"].as_int());

          HttpResp r_chat = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80}));
          CHECK(r_chat.status == 200);
          json::Value j_chat;
          CHECK(json::parse(r_chat.body, j_chat, &err));
          CHECK(j_tok["count"].as_int() == j_chat["usage"]["prompt_tokens"].as_int());

          // Truncated 24-byte PNG header must be rejected consistently by /v1/tokenize (HTTP 400).
          const std::string trunc_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABA";
          CHECK(http_post_json(port, "/v1/tokenize", make_chat_body({trunc_url})).status == 400);

          // Mismatched model_dim must be rejected consistently on both /v1/tokenize and /v1/chat/completions.
          be.set_model_dim(PD + 64);
          CHECK(http_post_json(port, "/v1/tokenize", make_chat_body({url_120x80})).status == 400);
          CHECK(http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80})).status == 400);
          be.set_model_dim(PD);
        }

        // Valid unpadded base64 must remain accepted
        std::string unpadded = b64_encode(png_120x80.data(), png_120x80.size());
        while (!unpadded.empty() && unpadded.back() == '=') unpadded.pop_back();
        json::Value jb_unpadded;
        CHECK(json::parse(R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + unpadded + R"("}})",
                          jb_unpadded, &err));
        bool ob = false;
        err.clear();
        CHECK(ve->encode_json_block(jb_unpadded, /*allow_local_file=*/false, &err, &ob) != nullptr);

        // Byte-cap overflow inside base64_decode (payload fits max_b64_chars due to whitespace slack, exceeds max_image_bytes)
        ds41::VisionLimits tight = orig_limits;
        tight.max_image_bytes = png_120x80.size() - 1;
        ve->set_limits(tight);
        json::Value jb_cap;
        CHECK(json::parse(R"({"type":"image_url","image_url":{"url":")" + url_120x80 + R"("}})", jb_cap, &err));
        ob = false;
        err.clear();
        CHECK(!ve->encode_json_block(jb_cap, /*allow_local_file=*/false, &err, &ob));
        CHECK(ob && !err.empty());
        CHECK(http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80})).status == 413);
        ve->set_limits(orig_limits);
      }

      // Invalid mmproj GGUF metadata rejected cleanly by VisionEncoder::load before allocation or division
      {
        struct BadMetaCase { int64_t nl, ps, ds, mp; };
        const std::vector<BadMetaCase> bad_cases = {
            {0, 14, 3, 7056},
            {-1, 14, 3, 7056},
            {512, 14, 3, 7056},
            {2, 0, 3, 7056},
            {2, -14, 3, 7056},
            {2, 512, 3, 7056},
            {2, 14, 0, 7056},
            {2, 14, -3, 7056},
            {2, 14, 64, 7056},
            {2, 14, 3, -1},
            {2, 14, 3, (int64_t)1 << 40},
        };
        for (const auto& c : bad_cases) {
          const std::string bad_path = write_bad_mmproj_meta(c.nl, c.ps, c.ds, c.mp);
          err.clear();
          auto bad_ve = ds41::VisionEncoder::load(bad_path, &err, false);
          unlink(bad_path.c_str());
          CHECK(!bad_ve && !err.empty());
        }

        // Malformed / truncated mmproj GGUF files rejected cleanly without throwing uncaught exceptions
        {
          const char bad_magic[] = "NOT_A_GGUF_FILE!";
          const std::string p_magic = write_raw_temp_file(bad_magic, sizeof(bad_magic) - 1);
          err.clear();
          auto ve_magic = ds41::VisionEncoder::load(p_magic, &err, false);
          unlink(p_magic.c_str());
          CHECK(!ve_magic && !err.empty());

          const uint8_t trunc_hdr[] = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
          const std::string p_trunc = write_raw_temp_file(trunc_hdr, sizeof(trunc_hdr));
          err.clear();
          auto ve_trunc = ds41::VisionEncoder::load(p_trunc, &err, false);
          unlink(p_trunc.c_str());
          CHECK(!ve_trunc && !err.empty());

          // Valid GGUF header with truncated tensor payload must fail cleanly without aborting
          SynthTensors S_trunc;
          const std::string full_gguf = write_synthetic_mmproj(2, 128, 2, 256, P, 3, PD, S_trunc, SynthWeightMode::F16);
          std::ifstream fin(full_gguf, std::ios::binary | std::ios::ate);
          CHECK(fin.good());
          const std::streamsize full_sz = fin.tellg();
          CHECK(full_sz > 128);
          std::vector<uint8_t> trunc_bytes((size_t)(full_sz - 64));
          fin.seekg(0);
          fin.read((char*)trunc_bytes.data(), (std::streamsize)trunc_bytes.size());
          fin.close();
          unlink(full_gguf.c_str());
          const std::string p_trunc_payload = write_raw_temp_file(trunc_bytes.data(), trunc_bytes.size());
          err.clear();
          auto ve_trunc_payload = ds41::VisionEncoder::load(p_trunc_payload, &err, false);
          unlink(p_trunc_payload.c_str());
          CHECK(!ve_trunc_payload && !err.empty());
        }

        // Oversized combined-dimension mmproj (passes individual bounds, exceeds total Metal weight cap)
        {
          struct OversizedCase { int64_t nl, d, h, i, ps, ds, pd; };
          const OversizedCase oversized_cases[] = {
              {64, 4096, 64, 16384, 14, 3, 4096},        // ~34 GB > 8 GiB cap
              {256, 65536, 1024, 262144, 256, 16, 65536}, // ~34 TiB > 8 GiB cap
          };
          for (const auto& oc : oversized_cases) {
            const std::string p_big = write_bad_mmproj_meta(oc.nl, oc.ps, oc.ds, 7056, oc.d, oc.h, oc.i, oc.pd);
            err.clear();
            auto ve_big = ds41::VisionEncoder::load(p_big, &err, false);
            unlink(p_big.c_str());
            CHECK(!ve_big && !err.empty());
          }
        }

        // plan_grid() with downsample == 1 and extreme aspect ratios must never yield best_h == 0 or best_w == 0
        {
          SynthTensors S1;
          const std::string r1_gguf = write_synthetic_mmproj(1, 128, 2, 256, P, /*R=*/1, PD, S1);
          err.clear();
          auto ve_r1 = ds41::VisionEncoder::load(r1_gguf, &err, false);
          unlink(r1_gguf.c_str());
          CHECK(ve_r1 && err.empty());
          const std::pair<int, int> extreme_dims[] = {
              {15312, 15}, {15, 7656}, {16384, 15}, {15, 16384}, {16384, 1}, {1, 16384},
          };
          for (auto [iw, ih] : extreme_dims) {
            int glh = 0, glw = 0, gbh = 0, gbw = 0;
            ve_r1->plan_grid(iw, ih, glh, glw, gbh, gbw);
            const int ntok = glh * (glw + 1) + 2;
            CHECK(gbh >= P && gbw >= P && gbh % P == 0 && gbw % P == 0);
            CHECK(glh >= 1 && glw >= 1 && ntok <= ve_r1->max_image_tokens());
          }
          const auto wide_png = make_test_png(15312, 15);
          std::vector<float> wide_patches;
          int wvh = 0, wvw = 0, wlh = 0, wlw = 0;
          bool ob = false;
          err.clear();
          CHECK(ve_r1->decode_to_patches(wide_png.data(), wide_png.size(), wide_patches, wvh, wvw, wlh, wlw, &err, &ob));
          CHECK(!ob && wvh >= 1 && wvw >= 1 && !wide_patches.empty());
        }
      }

      // Incompatible projector width (256 vs model_dim 5120) -> 400 Bad Request
      be.set_model_dim(5120);
      HttpResp r_dim = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80}));
      CHECK(r_dim.status == 400 && r_dim.body.find("projection_dim") != std::string::npos);

      srv.stop();
      printf("test_vision: Projector width, buffer bounds, pre-decode image memory caps, and HTTP 400/413 guards OK\n");
    }
  }

  // 3. Optional real 32-layer mmproj discovery + golden parity benchmark (if configured via env)
  const std::string mmproj = ds41::find_mmproj_path(Gguf::default_model_path());
  if (!mmproj.empty() && Gguf::exists(mmproj)) {
    std::string err;
    auto ve = ds41::VisionEncoder::load(mmproj, &err, false);
    CHECK(ve && err.empty());
    int lh = 0, lw = 0, bh = 0, bw = 0;
    ve->plan_grid(600, 400, lh, lw, bh, bw);
    CHECK(lh == 11 && lw == 16 && bh == 448 && bw == 672);
    printf("test_vision: Real 32-layer mmproj loaded (%s) and grid plan OK\n", mmproj.c_str());

    const std::string gdir = env_str("MACSEEK_VISION_GOLDEN_DIR", "");
    if (!gdir.empty()) {
      std::ifstream fp(gdir + "/golden_patches.bin", std::ios::binary);
      std::ifstream fe(gdir + "/golden_embeds.bin", std::ios::binary);
      std::ifstream fi(gdir + "/test_card.png", std::ios::binary | std::ios::ate);
      if (fp && fe && fi) {
        std::vector<float> ref_patches(1536 * 588), ref_embeds(176 * 5120);
        fp.read((char*)ref_patches.data(), (std::streamsize)(ref_patches.size() * 4));
        fe.read((char*)ref_embeds.data(), (std::streamsize)(ref_embeds.size() * 4));

        ds41::EncodedImageSpan span_a;
        std::vector<float> raw_a;
        Timer tv;
        ve->encode_patches(ref_patches.data(), 32, 48, 11, 16, span_a, &raw_a);
        double ms_v = tv.ms();
        double dot = 0, na = 0, nb = 0, max_err = 0, sum_err = 0;
        for (size_t i = 0; i < raw_a.size(); i++) {
          double a = raw_a[i], b = ref_embeds[i], diff = std::fabs(a - b);
          dot += a * b; na += a * a; nb += b * b;
          if (diff > max_err) max_err = diff;
          sum_err += diff;
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
        printf("test_vision: 32-layer ViT+Aligner parity (%.1f ms): cos=%.8f mean_err=%.2e max_err=%.2e\n",
               ms_v, cos_sim, sum_err / raw_a.size(), max_err);
        CHECK(cos_sim > 0.999999);
        CHECK(max_err < 1e-3);
      }
    }
  }
  return 0;
}
