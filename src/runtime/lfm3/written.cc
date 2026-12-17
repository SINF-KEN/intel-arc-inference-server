#include "runtime/lfm3/written.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <vector>

namespace runtime::lfm3 {

static_assert(sizeof(wchar_t) == 4, "a wchar_t holds one Unicode scalar");

std::wstring widen(std::string_view s) {
  std::wstring out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const auto b = static_cast<unsigned char>(s[i]);
    const int n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
    uint32_t c = n == 1 ? b : n == 2 ? b & 0x1F : n == 3 ? b & 0x0F : b & 0x07;
    bool ok = n != 0 && i + n <= s.size();
    for (int k = 1; ok && k < n; ++k) {
      const auto t = static_cast<unsigned char>(s[i + k]);
      ok = (t >> 6) == 2;
      c = c << 6 | (t & 0x3F);
    }
    out.push_back(ok ? wchar_t(c) : wchar_t(0xFFFD));
    i += ok ? n : 1;
  }
  return out;
}

std::string narrow(std::wstring_view s) {
  std::string out;
  out.reserve(s.size());
  for (wchar_t w : s) {
    const auto c = uint32_t(w);
    if (c < 0x80) {
      out += char(c);
    } else if (c < 0x800) {
      out += char(0xC0 | c >> 6);
      out += char(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += char(0xE0 | c >> 12);
      out += char(0x80 | (c >> 6 & 0x3F));
      out += char(0x80 | (c & 0x3F));
    } else {
      out += char(0xF0 | c >> 18);
      out += char(0x80 | (c >> 12 & 0x3F));
      out += char(0x80 | (c >> 6 & 0x3F));
      out += char(0x80 | (c & 0x3F));
    }
  }
  return out;
}

bool is_space(wchar_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

std::wstring strip(std::wstring_view s) {
  size_t a = 0, b = s.size();
  while (a < b && is_space(s[a])) ++a;
  while (b > a && is_space(s[b - 1])) --b;
  return std::wstring(s.substr(a, b - a));
}

std::wstring rstrip(std::wstring_view s) {
  size_t b = s.size();
  while (b > 0 && is_space(s[b - 1])) --b;
  return std::wstring(s.substr(0, b));
}

namespace {

// Python's NFKD of casefold with the combining marks dropped, character by character (exact per character: NFKD's
// reordering only moves the marks dropped), for U+0080-U+052F, U+1DC0-U+206F, U+20D0-U+20FF and U+FB00-U+FB06
// (unicodedata 17.0); the fullwidth ASCII forms map to ASCII and fold; the rest stays.
struct Fold {
  uint32_t cp;
  const wchar_t* to;
};
constexpr Fold kFold[] = {
    {0xa0, L" "}, {0xa8, L" "}, {0xaa, L"a"}, {0xaf, L" "}, {0xb2, L"2"}, {0xb3, L"3"}, {0xb4, L" "},
    {0xb5, L"\u03bc"}, {0xb8, L" "}, {0xb9, L"1"}, {0xba, L"o"}, {0xbc, L"1\u20444"}, {0xbd, L"1\u20442"},
    {0xbe, L"3\u20444"}, {0xc0, L"a"}, {0xc1, L"a"}, {0xc2, L"a"}, {0xc3, L"a"}, {0xc4, L"a"}, {0xc5, L"a"},
    {0xc6, L"\u00e6"}, {0xc7, L"c"}, {0xc8, L"e"}, {0xc9, L"e"}, {0xca, L"e"}, {0xcb, L"e"}, {0xcc, L"i"},
    {0xcd, L"i"}, {0xce, L"i"}, {0xcf, L"i"}, {0xd0, L"\u00f0"}, {0xd1, L"n"}, {0xd2, L"o"}, {0xd3, L"o"},
    {0xd4, L"o"}, {0xd5, L"o"}, {0xd6, L"o"}, {0xd8, L"\u00f8"}, {0xd9, L"u"}, {0xda, L"u"}, {0xdb, L"u"},
    {0xdc, L"u"}, {0xdd, L"y"}, {0xde, L"\u00fe"}, {0xdf, L"ss"}, {0xe0, L"a"}, {0xe1, L"a"}, {0xe2, L"a"},
    {0xe3, L"a"}, {0xe4, L"a"}, {0xe5, L"a"}, {0xe7, L"c"}, {0xe8, L"e"}, {0xe9, L"e"}, {0xea, L"e"}, {0xeb, L"e"},
    {0xec, L"i"}, {0xed, L"i"}, {0xee, L"i"}, {0xef, L"i"}, {0xf1, L"n"}, {0xf2, L"o"}, {0xf3, L"o"}, {0xf4, L"o"},
    {0xf5, L"o"}, {0xf6, L"o"}, {0xf9, L"u"}, {0xfa, L"u"}, {0xfb, L"u"}, {0xfc, L"u"}, {0xfd, L"y"}, {0xff, L"y"},
    {0x100, L"a"}, {0x101, L"a"}, {0x102, L"a"}, {0x103, L"a"}, {0x104, L"a"}, {0x105, L"a"}, {0x106, L"c"},
    {0x107, L"c"}, {0x108, L"c"}, {0x109, L"c"}, {0x10a, L"c"}, {0x10b, L"c"}, {0x10c, L"c"}, {0x10d, L"c"},
    {0x10e, L"d"}, {0x10f, L"d"}, {0x110, L"\u0111"}, {0x112, L"e"}, {0x113, L"e"}, {0x114, L"e"}, {0x115, L"e"},
    {0x116, L"e"}, {0x117, L"e"}, {0x118, L"e"}, {0x119, L"e"}, {0x11a, L"e"}, {0x11b, L"e"}, {0x11c, L"g"},
    {0x11d, L"g"}, {0x11e, L"g"}, {0x11f, L"g"}, {0x120, L"g"}, {0x121, L"g"}, {0x122, L"g"}, {0x123, L"g"},
    {0x124, L"h"}, {0x125, L"h"}, {0x126, L"\u0127"}, {0x128, L"i"}, {0x129, L"i"}, {0x12a, L"i"}, {0x12b, L"i"},
    {0x12c, L"i"}, {0x12d, L"i"}, {0x12e, L"i"}, {0x12f, L"i"}, {0x130, L"i"}, {0x132, L"ij"}, {0x133, L"ij"},
    {0x134, L"j"}, {0x135, L"j"}, {0x136, L"k"}, {0x137, L"k"}, {0x139, L"l"}, {0x13a, L"l"}, {0x13b, L"l"},
    {0x13c, L"l"}, {0x13d, L"l"}, {0x13e, L"l"}, {0x13f, L"l\u00b7"}, {0x140, L"l\u00b7"}, {0x141, L"\u0142"},
    {0x143, L"n"}, {0x144, L"n"}, {0x145, L"n"}, {0x146, L"n"}, {0x147, L"n"}, {0x148, L"n"}, {0x149, L"\u02bcn"},
    {0x14a, L"\u014b"}, {0x14c, L"o"}, {0x14d, L"o"}, {0x14e, L"o"}, {0x14f, L"o"}, {0x150, L"o"}, {0x151, L"o"},
    {0x152, L"\u0153"}, {0x154, L"r"}, {0x155, L"r"}, {0x156, L"r"}, {0x157, L"r"}, {0x158, L"r"}, {0x159, L"r"},
    {0x15a, L"s"}, {0x15b, L"s"}, {0x15c, L"s"}, {0x15d, L"s"}, {0x15e, L"s"}, {0x15f, L"s"}, {0x160, L"s"},
    {0x161, L"s"}, {0x162, L"t"}, {0x163, L"t"}, {0x164, L"t"}, {0x165, L"t"}, {0x166, L"\u0167"}, {0x168, L"u"},
    {0x169, L"u"}, {0x16a, L"u"}, {0x16b, L"u"}, {0x16c, L"u"}, {0x16d, L"u"}, {0x16e, L"u"}, {0x16f, L"u"},
    {0x170, L"u"}, {0x171, L"u"}, {0x172, L"u"}, {0x173, L"u"}, {0x174, L"w"}, {0x175, L"w"}, {0x176, L"y"},
    {0x177, L"y"}, {0x178, L"y"}, {0x179, L"z"}, {0x17a, L"z"}, {0x17b, L"z"}, {0x17c, L"z"}, {0x17d, L"z"},
    {0x17e, L"z"}, {0x17f, L"s"}, {0x181, L"\u0253"}, {0x182, L"\u0183"}, {0x184, L"\u0185"}, {0x186, L"\u0254"},
    {0x187, L"\u0188"}, {0x189, L"\u0256"}, {0x18a, L"\u0257"}, {0x18b, L"\u018c"}, {0x18e, L"\u01dd"},
    {0x18f, L"\u0259"}, {0x190, L"\u025b"}, {0x191, L"\u0192"}, {0x193, L"\u0260"}, {0x194, L"\u0263"},
    {0x196, L"\u0269"}, {0x197, L"\u0268"}, {0x198, L"\u0199"}, {0x19c, L"\u026f"}, {0x19d, L"\u0272"},
    {0x19f, L"\u0275"}, {0x1a0, L"o"}, {0x1a1, L"o"}, {0x1a2, L"\u01a3"}, {0x1a4, L"\u01a5"}, {0x1a6, L"\u0280"},
    {0x1a7, L"\u01a8"}, {0x1a9, L"\u0283"}, {0x1ac, L"\u01ad"}, {0x1ae, L"\u0288"}, {0x1af, L"u"}, {0x1b0, L"u"},
    {0x1b1, L"\u028a"}, {0x1b2, L"\u028b"}, {0x1b3, L"\u01b4"}, {0x1b5, L"\u01b6"}, {0x1b7, L"\u0292"},
    {0x1b8, L"\u01b9"}, {0x1bc, L"\u01bd"}, {0x1c4, L"dz"}, {0x1c5, L"dz"}, {0x1c6, L"dz"}, {0x1c7, L"lj"},
    {0x1c8, L"lj"}, {0x1c9, L"lj"}, {0x1ca, L"nj"}, {0x1cb, L"nj"}, {0x1cc, L"nj"}, {0x1cd, L"a"}, {0x1ce, L"a"},
    {0x1cf, L"i"}, {0x1d0, L"i"}, {0x1d1, L"o"}, {0x1d2, L"o"}, {0x1d3, L"u"}, {0x1d4, L"u"}, {0x1d5, L"u"},
    {0x1d6, L"u"}, {0x1d7, L"u"}, {0x1d8, L"u"}, {0x1d9, L"u"}, {0x1da, L"u"}, {0x1db, L"u"}, {0x1dc, L"u"},
    {0x1de, L"a"}, {0x1df, L"a"}, {0x1e0, L"a"}, {0x1e1, L"a"}, {0x1e2, L"\u00e6"}, {0x1e3, L"\u00e6"},
    {0x1e4, L"\u01e5"}, {0x1e6, L"g"}, {0x1e7, L"g"}, {0x1e8, L"k"}, {0x1e9, L"k"}, {0x1ea, L"o"}, {0x1eb, L"o"},
    {0x1ec, L"o"}, {0x1ed, L"o"}, {0x1ee, L"\u0292"}, {0x1ef, L"\u0292"}, {0x1f0, L"j"}, {0x1f1, L"dz"},
    {0x1f2, L"dz"}, {0x1f3, L"dz"}, {0x1f4, L"g"}, {0x1f5, L"g"}, {0x1f6, L"\u0195"}, {0x1f7, L"\u01bf"},
    {0x1f8, L"n"}, {0x1f9, L"n"}, {0x1fa, L"a"}, {0x1fb, L"a"}, {0x1fc, L"\u00e6"}, {0x1fd, L"\u00e6"},
    {0x1fe, L"\u00f8"}, {0x1ff, L"\u00f8"}, {0x200, L"a"}, {0x201, L"a"}, {0x202, L"a"}, {0x203, L"a"}, {0x204, L"e"},
    {0x205, L"e"}, {0x206, L"e"}, {0x207, L"e"}, {0x208, L"i"}, {0x209, L"i"}, {0x20a, L"i"}, {0x20b, L"i"},
    {0x20c, L"o"}, {0x20d, L"o"}, {0x20e, L"o"}, {0x20f, L"o"}, {0x210, L"r"}, {0x211, L"r"}, {0x212, L"r"},
    {0x213, L"r"}, {0x214, L"u"}, {0x215, L"u"}, {0x216, L"u"}, {0x217, L"u"}, {0x218, L"s"}, {0x219, L"s"},
    {0x21a, L"t"}, {0x21b, L"t"}, {0x21c, L"\u021d"}, {0x21e, L"h"}, {0x21f, L"h"}, {0x220, L"\u019e"},
    {0x222, L"\u0223"}, {0x224, L"\u0225"}, {0x226, L"a"}, {0x227, L"a"}, {0x228, L"e"}, {0x229, L"e"}, {0x22a, L"o"},
    {0x22b, L"o"}, {0x22c, L"o"}, {0x22d, L"o"}, {0x22e, L"o"}, {0x22f, L"o"}, {0x230, L"o"}, {0x231, L"o"},
    {0x232, L"y"}, {0x233, L"y"}, {0x23a, L"\u2c65"}, {0x23b, L"\u023c"}, {0x23d, L"\u019a"}, {0x23e, L"\u2c66"},
    {0x241, L"\u0242"}, {0x243, L"\u0180"}, {0x244, L"\u0289"}, {0x245, L"\u028c"}, {0x246, L"\u0247"},
    {0x248, L"\u0249"}, {0x24a, L"\u024b"}, {0x24c, L"\u024d"}, {0x24e, L"\u024f"}, {0x2b0, L"h"}, {0x2b1, L"\u0266"},
    {0x2b2, L"j"}, {0x2b3, L"r"}, {0x2b4, L"\u0279"}, {0x2b5, L"\u027b"}, {0x2b6, L"\u0281"}, {0x2b7, L"w"},
    {0x2b8, L"y"}, {0x2d8, L" "}, {0x2d9, L" "}, {0x2da, L" "}, {0x2db, L" "}, {0x2dc, L" "}, {0x2dd, L" "},
    {0x2e0, L"\u0263"}, {0x2e1, L"l"}, {0x2e2, L"s"}, {0x2e3, L"x"}, {0x2e4, L"\u0295"}, {0x300, L""}, {0x301, L""},
    {0x302, L""}, {0x303, L""}, {0x304, L""}, {0x305, L""}, {0x306, L""}, {0x307, L""}, {0x308, L""}, {0x309, L""},
    {0x30a, L""}, {0x30b, L""}, {0x30c, L""}, {0x30d, L""}, {0x30e, L""}, {0x30f, L""}, {0x310, L""}, {0x311, L""},
    {0x312, L""}, {0x313, L""}, {0x314, L""}, {0x315, L""}, {0x316, L""}, {0x317, L""}, {0x318, L""}, {0x319, L""},
    {0x31a, L""}, {0x31b, L""}, {0x31c, L""}, {0x31d, L""}, {0x31e, L""}, {0x31f, L""}, {0x320, L""}, {0x321, L""},
    {0x322, L""}, {0x323, L""}, {0x324, L""}, {0x325, L""}, {0x326, L""}, {0x327, L""}, {0x328, L""}, {0x329, L""},
    {0x32a, L""}, {0x32b, L""}, {0x32c, L""}, {0x32d, L""}, {0x32e, L""}, {0x32f, L""}, {0x330, L""}, {0x331, L""},
    {0x332, L""}, {0x333, L""}, {0x334, L""}, {0x335, L""}, {0x336, L""}, {0x337, L""}, {0x338, L""}, {0x339, L""},
    {0x33a, L""}, {0x33b, L""}, {0x33c, L""}, {0x33d, L""}, {0x33e, L""}, {0x33f, L""}, {0x340, L""}, {0x341, L""},
    {0x342, L""}, {0x343, L""}, {0x344, L""}, {0x345, L"\u03b9"}, {0x346, L""}, {0x347, L""}, {0x348, L""},
    {0x349, L""}, {0x34a, L""}, {0x34b, L""}, {0x34c, L""}, {0x34d, L""}, {0x34e, L""}, {0x350, L""}, {0x351, L""},
    {0x352, L""}, {0x353, L""}, {0x354, L""}, {0x355, L""}, {0x356, L""}, {0x357, L""}, {0x358, L""}, {0x359, L""},
    {0x35a, L""}, {0x35b, L""}, {0x35c, L""}, {0x35d, L""}, {0x35e, L""}, {0x35f, L""}, {0x360, L""}, {0x361, L""},
    {0x362, L""}, {0x363, L""}, {0x364, L""}, {0x365, L""}, {0x366, L""}, {0x367, L""}, {0x368, L""}, {0x369, L""},
    {0x36a, L""}, {0x36b, L""}, {0x36c, L""}, {0x36d, L""}, {0x36e, L""}, {0x36f, L""}, {0x370, L"\u0371"},
    {0x372, L"\u0373"}, {0x374, L"\u02b9"}, {0x376, L"\u0377"}, {0x37a, L" "}, {0x37e, L";"}, {0x37f, L"\u03f3"},
    {0x384, L" "}, {0x385, L" "}, {0x386, L"\u03b1"}, {0x387, L"\u00b7"}, {0x388, L"\u03b5"}, {0x389, L"\u03b7"},
    {0x38a, L"\u03b9"}, {0x38c, L"\u03bf"}, {0x38e, L"\u03c5"}, {0x38f, L"\u03c9"}, {0x390, L"\u03b9"},
    {0x391, L"\u03b1"}, {0x392, L"\u03b2"}, {0x393, L"\u03b3"}, {0x394, L"\u03b4"}, {0x395, L"\u03b5"},
    {0x396, L"\u03b6"}, {0x397, L"\u03b7"}, {0x398, L"\u03b8"}, {0x399, L"\u03b9"}, {0x39a, L"\u03ba"},
    {0x39b, L"\u03bb"}, {0x39c, L"\u03bc"}, {0x39d, L"\u03bd"}, {0x39e, L"\u03be"}, {0x39f, L"\u03bf"},
    {0x3a0, L"\u03c0"}, {0x3a1, L"\u03c1"}, {0x3a3, L"\u03c3"}, {0x3a4, L"\u03c4"}, {0x3a5, L"\u03c5"},
    {0x3a6, L"\u03c6"}, {0x3a7, L"\u03c7"}, {0x3a8, L"\u03c8"}, {0x3a9, L"\u03c9"}, {0x3aa, L"\u03b9"},
    {0x3ab, L"\u03c5"}, {0x3ac, L"\u03b1"}, {0x3ad, L"\u03b5"}, {0x3ae, L"\u03b7"}, {0x3af, L"\u03b9"},
    {0x3b0, L"\u03c5"}, {0x3c2, L"\u03c3"}, {0x3ca, L"\u03b9"}, {0x3cb, L"\u03c5"}, {0x3cc, L"\u03bf"},
    {0x3cd, L"\u03c5"}, {0x3ce, L"\u03c9"}, {0x3cf, L"\u03d7"}, {0x3d0, L"\u03b2"}, {0x3d1, L"\u03b8"},
    {0x3d2, L"\u03a5"}, {0x3d3, L"\u03a5"}, {0x3d4, L"\u03a5"}, {0x3d5, L"\u03c6"}, {0x3d6, L"\u03c0"},
    {0x3d8, L"\u03d9"}, {0x3da, L"\u03db"}, {0x3dc, L"\u03dd"}, {0x3de, L"\u03df"}, {0x3e0, L"\u03e1"},
    {0x3e2, L"\u03e3"}, {0x3e4, L"\u03e5"}, {0x3e6, L"\u03e7"}, {0x3e8, L"\u03e9"}, {0x3ea, L"\u03eb"},
    {0x3ec, L"\u03ed"}, {0x3ee, L"\u03ef"}, {0x3f0, L"\u03ba"}, {0x3f1, L"\u03c1"}, {0x3f2, L"\u03c2"},
    {0x3f4, L"\u03b8"}, {0x3f5, L"\u03b5"}, {0x3f7, L"\u03f8"}, {0x3f9, L"\u03c2"}, {0x3fa, L"\u03fb"},
    {0x3fd, L"\u037b"}, {0x3fe, L"\u037c"}, {0x3ff, L"\u037d"}, {0x400, L"\u0435"}, {0x401, L"\u0435"},
    {0x402, L"\u0452"}, {0x403, L"\u0433"}, {0x404, L"\u0454"}, {0x405, L"\u0455"}, {0x406, L"\u0456"},
    {0x407, L"\u0456"}, {0x408, L"\u0458"}, {0x409, L"\u0459"}, {0x40a, L"\u045a"}, {0x40b, L"\u045b"},
    {0x40c, L"\u043a"}, {0x40d, L"\u0438"}, {0x40e, L"\u0443"}, {0x40f, L"\u045f"}, {0x410, L"\u0430"},
    {0x411, L"\u0431"}, {0x412, L"\u0432"}, {0x413, L"\u0433"}, {0x414, L"\u0434"}, {0x415, L"\u0435"},
    {0x416, L"\u0436"}, {0x417, L"\u0437"}, {0x418, L"\u0438"}, {0x419, L"\u0438"}, {0x41a, L"\u043a"},
    {0x41b, L"\u043b"}, {0x41c, L"\u043c"}, {0x41d, L"\u043d"}, {0x41e, L"\u043e"}, {0x41f, L"\u043f"},
    {0x420, L"\u0440"}, {0x421, L"\u0441"}, {0x422, L"\u0442"}, {0x423, L"\u0443"}, {0x424, L"\u0444"},
    {0x425, L"\u0445"}, {0x426, L"\u0446"}, {0x427, L"\u0447"}, {0x428, L"\u0448"}, {0x429, L"\u0449"},
    {0x42a, L"\u044a"}, {0x42b, L"\u044b"}, {0x42c, L"\u044c"}, {0x42d, L"\u044d"}, {0x42e, L"\u044e"},
    {0x42f, L"\u044f"}, {0x439, L"\u0438"}, {0x450, L"\u0435"}, {0x451, L"\u0435"}, {0x453, L"\u0433"},
    {0x457, L"\u0456"}, {0x45c, L"\u043a"}, {0x45d, L"\u0438"}, {0x45e, L"\u0443"}, {0x460, L"\u0461"},
    {0x462, L"\u0463"}, {0x464, L"\u0465"}, {0x466, L"\u0467"}, {0x468, L"\u0469"}, {0x46a, L"\u046b"},
    {0x46c, L"\u046d"}, {0x46e, L"\u046f"}, {0x470, L"\u0471"}, {0x472, L"\u0473"}, {0x474, L"\u0475"},
    {0x476, L"\u0475"}, {0x477, L"\u0475"}, {0x478, L"\u0479"}, {0x47a, L"\u047b"}, {0x47c, L"\u047d"},
    {0x47e, L"\u047f"}, {0x480, L"\u0481"}, {0x483, L""}, {0x484, L""}, {0x485, L""}, {0x486, L""}, {0x487, L""},
    {0x48a, L"\u048b"}, {0x48c, L"\u048d"}, {0x48e, L"\u048f"}, {0x490, L"\u0491"}, {0x492, L"\u0493"},
    {0x494, L"\u0495"}, {0x496, L"\u0497"}, {0x498, L"\u0499"}, {0x49a, L"\u049b"}, {0x49c, L"\u049d"},
    {0x49e, L"\u049f"}, {0x4a0, L"\u04a1"}, {0x4a2, L"\u04a3"}, {0x4a4, L"\u04a5"}, {0x4a6, L"\u04a7"},
    {0x4a8, L"\u04a9"}, {0x4aa, L"\u04ab"}, {0x4ac, L"\u04ad"}, {0x4ae, L"\u04af"}, {0x4b0, L"\u04b1"},
    {0x4b2, L"\u04b3"}, {0x4b4, L"\u04b5"}, {0x4b6, L"\u04b7"}, {0x4b8, L"\u04b9"}, {0x4ba, L"\u04bb"},
    {0x4bc, L"\u04bd"}, {0x4be, L"\u04bf"}, {0x4c0, L"\u04cf"}, {0x4c1, L"\u0436"}, {0x4c2, L"\u0436"},
    {0x4c3, L"\u04c4"}, {0x4c5, L"\u04c6"}, {0x4c7, L"\u04c8"}, {0x4c9, L"\u04ca"}, {0x4cb, L"\u04cc"},
    {0x4cd, L"\u04ce"}, {0x4d0, L"\u0430"}, {0x4d1, L"\u0430"}, {0x4d2, L"\u0430"}, {0x4d3, L"\u0430"},
    {0x4d4, L"\u04d5"}, {0x4d6, L"\u0435"}, {0x4d7, L"\u0435"}, {0x4d8, L"\u04d9"}, {0x4da, L"\u04d9"},
    {0x4db, L"\u04d9"}, {0x4dc, L"\u0436"}, {0x4dd, L"\u0436"}, {0x4de, L"\u0437"}, {0x4df, L"\u0437"},
    {0x4e0, L"\u04e1"}, {0x4e2, L"\u0438"}, {0x4e3, L"\u0438"}, {0x4e4, L"\u0438"}, {0x4e5, L"\u0438"},
    {0x4e6, L"\u043e"}, {0x4e7, L"\u043e"}, {0x4e8, L"\u04e9"}, {0x4ea, L"\u04e9"}, {0x4eb, L"\u04e9"},
    {0x4ec, L"\u044d"}, {0x4ed, L"\u044d"}, {0x4ee, L"\u0443"}, {0x4ef, L"\u0443"}, {0x4f0, L"\u0443"},
    {0x4f1, L"\u0443"}, {0x4f2, L"\u0443"}, {0x4f3, L"\u0443"}, {0x4f4, L"\u0447"}, {0x4f5, L"\u0447"},
    {0x4f6, L"\u04f7"}, {0x4f8, L"\u044b"}, {0x4f9, L"\u044b"}, {0x4fa, L"\u04fb"}, {0x4fc, L"\u04fd"},
    {0x4fe, L"\u04ff"}, {0x500, L"\u0501"}, {0x502, L"\u0503"}, {0x504, L"\u0505"}, {0x506, L"\u0507"},
    {0x508, L"\u0509"}, {0x50a, L"\u050b"}, {0x50c, L"\u050d"}, {0x50e, L"\u050f"}, {0x510, L"\u0511"},
    {0x512, L"\u0513"}, {0x514, L"\u0515"}, {0x516, L"\u0517"}, {0x518, L"\u0519"}, {0x51a, L"\u051b"},
    {0x51c, L"\u051d"}, {0x51e, L"\u051f"}, {0x520, L"\u0521"}, {0x522, L"\u0523"}, {0x524, L"\u0525"},
    {0x526, L"\u0527"}, {0x528, L"\u0529"}, {0x52a, L"\u052b"}, {0x52c, L"\u052d"}, {0x52e, L"\u052f"}, {0x1dc0, L""},
    {0x1dc1, L""}, {0x1dc2, L""}, {0x1dc3, L""}, {0x1dc4, L""}, {0x1dc5, L""}, {0x1dc6, L""}, {0x1dc7, L""},
    {0x1dc8, L""}, {0x1dc9, L""}, {0x1dca, L""}, {0x1dcb, L""}, {0x1dcc, L""}, {0x1dcd, L""}, {0x1dce, L""},
    {0x1dcf, L""}, {0x1dd0, L""}, {0x1dd1, L""}, {0x1dd2, L""}, {0x1dd3, L""}, {0x1dd4, L""}, {0x1dd5, L""},
    {0x1dd6, L""}, {0x1dd7, L""}, {0x1dd8, L""}, {0x1dd9, L""}, {0x1dda, L""}, {0x1ddb, L""}, {0x1ddc, L""},
    {0x1ddd, L""}, {0x1dde, L""}, {0x1ddf, L""}, {0x1de0, L""}, {0x1de1, L""}, {0x1de2, L""}, {0x1de3, L""},
    {0x1de4, L""}, {0x1de5, L""}, {0x1de6, L""}, {0x1de7, L""}, {0x1de8, L""}, {0x1de9, L""}, {0x1dea, L""},
    {0x1deb, L""}, {0x1dec, L""}, {0x1ded, L""}, {0x1dee, L""}, {0x1def, L""}, {0x1df0, L""}, {0x1df1, L""},
    {0x1df2, L""}, {0x1df3, L""}, {0x1df4, L""}, {0x1df5, L""}, {0x1df6, L""}, {0x1df7, L""}, {0x1df8, L""},
    {0x1df9, L""}, {0x1dfa, L""}, {0x1dfb, L""}, {0x1dfc, L""}, {0x1dfd, L""}, {0x1dfe, L""}, {0x1dff, L""},
    {0x1e00, L"a"}, {0x1e01, L"a"}, {0x1e02, L"b"}, {0x1e03, L"b"}, {0x1e04, L"b"}, {0x1e05, L"b"}, {0x1e06, L"b"},
    {0x1e07, L"b"}, {0x1e08, L"c"}, {0x1e09, L"c"}, {0x1e0a, L"d"}, {0x1e0b, L"d"}, {0x1e0c, L"d"}, {0x1e0d, L"d"},
    {0x1e0e, L"d"}, {0x1e0f, L"d"}, {0x1e10, L"d"}, {0x1e11, L"d"}, {0x1e12, L"d"}, {0x1e13, L"d"}, {0x1e14, L"e"},
    {0x1e15, L"e"}, {0x1e16, L"e"}, {0x1e17, L"e"}, {0x1e18, L"e"}, {0x1e19, L"e"}, {0x1e1a, L"e"}, {0x1e1b, L"e"},
    {0x1e1c, L"e"}, {0x1e1d, L"e"}, {0x1e1e, L"f"}, {0x1e1f, L"f"}, {0x1e20, L"g"}, {0x1e21, L"g"}, {0x1e22, L"h"},
    {0x1e23, L"h"}, {0x1e24, L"h"}, {0x1e25, L"h"}, {0x1e26, L"h"}, {0x1e27, L"h"}, {0x1e28, L"h"}, {0x1e29, L"h"},
    {0x1e2a, L"h"}, {0x1e2b, L"h"}, {0x1e2c, L"i"}, {0x1e2d, L"i"}, {0x1e2e, L"i"}, {0x1e2f, L"i"}, {0x1e30, L"k"},
    {0x1e31, L"k"}, {0x1e32, L"k"}, {0x1e33, L"k"}, {0x1e34, L"k"}, {0x1e35, L"k"}, {0x1e36, L"l"}, {0x1e37, L"l"},
    {0x1e38, L"l"}, {0x1e39, L"l"}, {0x1e3a, L"l"}, {0x1e3b, L"l"}, {0x1e3c, L"l"}, {0x1e3d, L"l"}, {0x1e3e, L"m"},
    {0x1e3f, L"m"}, {0x1e40, L"m"}, {0x1e41, L"m"}, {0x1e42, L"m"}, {0x1e43, L"m"}, {0x1e44, L"n"}, {0x1e45, L"n"},
    {0x1e46, L"n"}, {0x1e47, L"n"}, {0x1e48, L"n"}, {0x1e49, L"n"}, {0x1e4a, L"n"}, {0x1e4b, L"n"}, {0x1e4c, L"o"},
    {0x1e4d, L"o"}, {0x1e4e, L"o"}, {0x1e4f, L"o"}, {0x1e50, L"o"}, {0x1e51, L"o"}, {0x1e52, L"o"}, {0x1e53, L"o"},
    {0x1e54, L"p"}, {0x1e55, L"p"}, {0x1e56, L"p"}, {0x1e57, L"p"}, {0x1e58, L"r"}, {0x1e59, L"r"}, {0x1e5a, L"r"},
    {0x1e5b, L"r"}, {0x1e5c, L"r"}, {0x1e5d, L"r"}, {0x1e5e, L"r"}, {0x1e5f, L"r"}, {0x1e60, L"s"}, {0x1e61, L"s"},
    {0x1e62, L"s"}, {0x1e63, L"s"}, {0x1e64, L"s"}, {0x1e65, L"s"}, {0x1e66, L"s"}, {0x1e67, L"s"}, {0x1e68, L"s"},
    {0x1e69, L"s"}, {0x1e6a, L"t"}, {0x1e6b, L"t"}, {0x1e6c, L"t"}, {0x1e6d, L"t"}, {0x1e6e, L"t"}, {0x1e6f, L"t"},
    {0x1e70, L"t"}, {0x1e71, L"t"}, {0x1e72, L"u"}, {0x1e73, L"u"}, {0x1e74, L"u"}, {0x1e75, L"u"}, {0x1e76, L"u"},
    {0x1e77, L"u"}, {0x1e78, L"u"}, {0x1e79, L"u"}, {0x1e7a, L"u"}, {0x1e7b, L"u"}, {0x1e7c, L"v"}, {0x1e7d, L"v"},
    {0x1e7e, L"v"}, {0x1e7f, L"v"}, {0x1e80, L"w"}, {0x1e81, L"w"}, {0x1e82, L"w"}, {0x1e83, L"w"}, {0x1e84, L"w"},
    {0x1e85, L"w"}, {0x1e86, L"w"}, {0x1e87, L"w"}, {0x1e88, L"w"}, {0x1e89, L"w"}, {0x1e8a, L"x"}, {0x1e8b, L"x"},
    {0x1e8c, L"x"}, {0x1e8d, L"x"}, {0x1e8e, L"y"}, {0x1e8f, L"y"}, {0x1e90, L"z"}, {0x1e91, L"z"}, {0x1e92, L"z"},
    {0x1e93, L"z"}, {0x1e94, L"z"}, {0x1e95, L"z"}, {0x1e96, L"h"}, {0x1e97, L"t"}, {0x1e98, L"w"}, {0x1e99, L"y"},
    {0x1e9a, L"a\u02be"}, {0x1e9b, L"s"}, {0x1e9e, L"ss"}, {0x1ea0, L"a"}, {0x1ea1, L"a"}, {0x1ea2, L"a"},
    {0x1ea3, L"a"}, {0x1ea4, L"a"}, {0x1ea5, L"a"}, {0x1ea6, L"a"}, {0x1ea7, L"a"}, {0x1ea8, L"a"}, {0x1ea9, L"a"},
    {0x1eaa, L"a"}, {0x1eab, L"a"}, {0x1eac, L"a"}, {0x1ead, L"a"}, {0x1eae, L"a"}, {0x1eaf, L"a"}, {0x1eb0, L"a"},
    {0x1eb1, L"a"}, {0x1eb2, L"a"}, {0x1eb3, L"a"}, {0x1eb4, L"a"}, {0x1eb5, L"a"}, {0x1eb6, L"a"}, {0x1eb7, L"a"},
    {0x1eb8, L"e"}, {0x1eb9, L"e"}, {0x1eba, L"e"}, {0x1ebb, L"e"}, {0x1ebc, L"e"}, {0x1ebd, L"e"}, {0x1ebe, L"e"},
    {0x1ebf, L"e"}, {0x1ec0, L"e"}, {0x1ec1, L"e"}, {0x1ec2, L"e"}, {0x1ec3, L"e"}, {0x1ec4, L"e"}, {0x1ec5, L"e"},
    {0x1ec6, L"e"}, {0x1ec7, L"e"}, {0x1ec8, L"i"}, {0x1ec9, L"i"}, {0x1eca, L"i"}, {0x1ecb, L"i"}, {0x1ecc, L"o"},
    {0x1ecd, L"o"}, {0x1ece, L"o"}, {0x1ecf, L"o"}, {0x1ed0, L"o"}, {0x1ed1, L"o"}, {0x1ed2, L"o"}, {0x1ed3, L"o"},
    {0x1ed4, L"o"}, {0x1ed5, L"o"}, {0x1ed6, L"o"}, {0x1ed7, L"o"}, {0x1ed8, L"o"}, {0x1ed9, L"o"}, {0x1eda, L"o"},
    {0x1edb, L"o"}, {0x1edc, L"o"}, {0x1edd, L"o"}, {0x1ede, L"o"}, {0x1edf, L"o"}, {0x1ee0, L"o"}, {0x1ee1, L"o"},
    {0x1ee2, L"o"}, {0x1ee3, L"o"}, {0x1ee4, L"u"}, {0x1ee5, L"u"}, {0x1ee6, L"u"}, {0x1ee7, L"u"}, {0x1ee8, L"u"},
    {0x1ee9, L"u"}, {0x1eea, L"u"}, {0x1eeb, L"u"}, {0x1eec, L"u"}, {0x1eed, L"u"}, {0x1eee, L"u"}, {0x1eef, L"u"},
    {0x1ef0, L"u"}, {0x1ef1, L"u"}, {0x1ef2, L"y"}, {0x1ef3, L"y"}, {0x1ef4, L"y"}, {0x1ef5, L"y"}, {0x1ef6, L"y"},
    {0x1ef7, L"y"}, {0x1ef8, L"y"}, {0x1ef9, L"y"}, {0x1efa, L"\u1efb"}, {0x1efc, L"\u1efd"}, {0x1efe, L"\u1eff"},
    {0x1f00, L"\u03b1"}, {0x1f01, L"\u03b1"}, {0x1f02, L"\u03b1"}, {0x1f03, L"\u03b1"}, {0x1f04, L"\u03b1"},
    {0x1f05, L"\u03b1"}, {0x1f06, L"\u03b1"}, {0x1f07, L"\u03b1"}, {0x1f08, L"\u03b1"}, {0x1f09, L"\u03b1"},
    {0x1f0a, L"\u03b1"}, {0x1f0b, L"\u03b1"}, {0x1f0c, L"\u03b1"}, {0x1f0d, L"\u03b1"}, {0x1f0e, L"\u03b1"},
    {0x1f0f, L"\u03b1"}, {0x1f10, L"\u03b5"}, {0x1f11, L"\u03b5"}, {0x1f12, L"\u03b5"}, {0x1f13, L"\u03b5"},
    {0x1f14, L"\u03b5"}, {0x1f15, L"\u03b5"}, {0x1f18, L"\u03b5"}, {0x1f19, L"\u03b5"}, {0x1f1a, L"\u03b5"},
    {0x1f1b, L"\u03b5"}, {0x1f1c, L"\u03b5"}, {0x1f1d, L"\u03b5"}, {0x1f20, L"\u03b7"}, {0x1f21, L"\u03b7"},
    {0x1f22, L"\u03b7"}, {0x1f23, L"\u03b7"}, {0x1f24, L"\u03b7"}, {0x1f25, L"\u03b7"}, {0x1f26, L"\u03b7"},
    {0x1f27, L"\u03b7"}, {0x1f28, L"\u03b7"}, {0x1f29, L"\u03b7"}, {0x1f2a, L"\u03b7"}, {0x1f2b, L"\u03b7"},
    {0x1f2c, L"\u03b7"}, {0x1f2d, L"\u03b7"}, {0x1f2e, L"\u03b7"}, {0x1f2f, L"\u03b7"}, {0x1f30, L"\u03b9"},
    {0x1f31, L"\u03b9"}, {0x1f32, L"\u03b9"}, {0x1f33, L"\u03b9"}, {0x1f34, L"\u03b9"}, {0x1f35, L"\u03b9"},
    {0x1f36, L"\u03b9"}, {0x1f37, L"\u03b9"}, {0x1f38, L"\u03b9"}, {0x1f39, L"\u03b9"}, {0x1f3a, L"\u03b9"},
    {0x1f3b, L"\u03b9"}, {0x1f3c, L"\u03b9"}, {0x1f3d, L"\u03b9"}, {0x1f3e, L"\u03b9"}, {0x1f3f, L"\u03b9"},
    {0x1f40, L"\u03bf"}, {0x1f41, L"\u03bf"}, {0x1f42, L"\u03bf"}, {0x1f43, L"\u03bf"}, {0x1f44, L"\u03bf"},
    {0x1f45, L"\u03bf"}, {0x1f48, L"\u03bf"}, {0x1f49, L"\u03bf"}, {0x1f4a, L"\u03bf"}, {0x1f4b, L"\u03bf"},
    {0x1f4c, L"\u03bf"}, {0x1f4d, L"\u03bf"}, {0x1f50, L"\u03c5"}, {0x1f51, L"\u03c5"}, {0x1f52, L"\u03c5"},
    {0x1f53, L"\u03c5"}, {0x1f54, L"\u03c5"}, {0x1f55, L"\u03c5"}, {0x1f56, L"\u03c5"}, {0x1f57, L"\u03c5"},
    {0x1f59, L"\u03c5"}, {0x1f5b, L"\u03c5"}, {0x1f5d, L"\u03c5"}, {0x1f5f, L"\u03c5"}, {0x1f60, L"\u03c9"},
    {0x1f61, L"\u03c9"}, {0x1f62, L"\u03c9"}, {0x1f63, L"\u03c9"}, {0x1f64, L"\u03c9"}, {0x1f65, L"\u03c9"},
    {0x1f66, L"\u03c9"}, {0x1f67, L"\u03c9"}, {0x1f68, L"\u03c9"}, {0x1f69, L"\u03c9"}, {0x1f6a, L"\u03c9"},
    {0x1f6b, L"\u03c9"}, {0x1f6c, L"\u03c9"}, {0x1f6d, L"\u03c9"}, {0x1f6e, L"\u03c9"}, {0x1f6f, L"\u03c9"},
    {0x1f70, L"\u03b1"}, {0x1f71, L"\u03b1"}, {0x1f72, L"\u03b5"}, {0x1f73, L"\u03b5"}, {0x1f74, L"\u03b7"},
    {0x1f75, L"\u03b7"}, {0x1f76, L"\u03b9"}, {0x1f77, L"\u03b9"}, {0x1f78, L"\u03bf"}, {0x1f79, L"\u03bf"},
    {0x1f7a, L"\u03c5"}, {0x1f7b, L"\u03c5"}, {0x1f7c, L"\u03c9"}, {0x1f7d, L"\u03c9"}, {0x1f80, L"\u03b1\u03b9"},
    {0x1f81, L"\u03b1\u03b9"}, {0x1f82, L"\u03b1\u03b9"}, {0x1f83, L"\u03b1\u03b9"}, {0x1f84, L"\u03b1\u03b9"},
    {0x1f85, L"\u03b1\u03b9"}, {0x1f86, L"\u03b1\u03b9"}, {0x1f87, L"\u03b1\u03b9"}, {0x1f88, L"\u03b1\u03b9"},
    {0x1f89, L"\u03b1\u03b9"}, {0x1f8a, L"\u03b1\u03b9"}, {0x1f8b, L"\u03b1\u03b9"}, {0x1f8c, L"\u03b1\u03b9"},
    {0x1f8d, L"\u03b1\u03b9"}, {0x1f8e, L"\u03b1\u03b9"}, {0x1f8f, L"\u03b1\u03b9"}, {0x1f90, L"\u03b7\u03b9"},
    {0x1f91, L"\u03b7\u03b9"}, {0x1f92, L"\u03b7\u03b9"}, {0x1f93, L"\u03b7\u03b9"}, {0x1f94, L"\u03b7\u03b9"},
    {0x1f95, L"\u03b7\u03b9"}, {0x1f96, L"\u03b7\u03b9"}, {0x1f97, L"\u03b7\u03b9"}, {0x1f98, L"\u03b7\u03b9"},
    {0x1f99, L"\u03b7\u03b9"}, {0x1f9a, L"\u03b7\u03b9"}, {0x1f9b, L"\u03b7\u03b9"}, {0x1f9c, L"\u03b7\u03b9"},
    {0x1f9d, L"\u03b7\u03b9"}, {0x1f9e, L"\u03b7\u03b9"}, {0x1f9f, L"\u03b7\u03b9"}, {0x1fa0, L"\u03c9\u03b9"},
    {0x1fa1, L"\u03c9\u03b9"}, {0x1fa2, L"\u03c9\u03b9"}, {0x1fa3, L"\u03c9\u03b9"}, {0x1fa4, L"\u03c9\u03b9"},
    {0x1fa5, L"\u03c9\u03b9"}, {0x1fa6, L"\u03c9\u03b9"}, {0x1fa7, L"\u03c9\u03b9"}, {0x1fa8, L"\u03c9\u03b9"},
    {0x1fa9, L"\u03c9\u03b9"}, {0x1faa, L"\u03c9\u03b9"}, {0x1fab, L"\u03c9\u03b9"}, {0x1fac, L"\u03c9\u03b9"},
    {0x1fad, L"\u03c9\u03b9"}, {0x1fae, L"\u03c9\u03b9"}, {0x1faf, L"\u03c9\u03b9"}, {0x1fb0, L"\u03b1"},
    {0x1fb1, L"\u03b1"}, {0x1fb2, L"\u03b1\u03b9"}, {0x1fb3, L"\u03b1\u03b9"}, {0x1fb4, L"\u03b1\u03b9"},
    {0x1fb6, L"\u03b1"}, {0x1fb7, L"\u03b1\u03b9"}, {0x1fb8, L"\u03b1"}, {0x1fb9, L"\u03b1"}, {0x1fba, L"\u03b1"},
    {0x1fbb, L"\u03b1"}, {0x1fbc, L"\u03b1\u03b9"}, {0x1fbd, L" "}, {0x1fbe, L"\u03b9"}, {0x1fbf, L" "},
    {0x1fc0, L" "}, {0x1fc1, L" "}, {0x1fc2, L"\u03b7\u03b9"}, {0x1fc3, L"\u03b7\u03b9"}, {0x1fc4, L"\u03b7\u03b9"},
    {0x1fc6, L"\u03b7"}, {0x1fc7, L"\u03b7\u03b9"}, {0x1fc8, L"\u03b5"}, {0x1fc9, L"\u03b5"}, {0x1fca, L"\u03b7"},
    {0x1fcb, L"\u03b7"}, {0x1fcc, L"\u03b7\u03b9"}, {0x1fcd, L" "}, {0x1fce, L" "}, {0x1fcf, L" "},
    {0x1fd0, L"\u03b9"}, {0x1fd1, L"\u03b9"}, {0x1fd2, L"\u03b9"}, {0x1fd3, L"\u03b9"}, {0x1fd6, L"\u03b9"},
    {0x1fd7, L"\u03b9"}, {0x1fd8, L"\u03b9"}, {0x1fd9, L"\u03b9"}, {0x1fda, L"\u03b9"}, {0x1fdb, L"\u03b9"},
    {0x1fdd, L" "}, {0x1fde, L" "}, {0x1fdf, L" "}, {0x1fe0, L"\u03c5"}, {0x1fe1, L"\u03c5"}, {0x1fe2, L"\u03c5"},
    {0x1fe3, L"\u03c5"}, {0x1fe4, L"\u03c1"}, {0x1fe5, L"\u03c1"}, {0x1fe6, L"\u03c5"}, {0x1fe7, L"\u03c5"},
    {0x1fe8, L"\u03c5"}, {0x1fe9, L"\u03c5"}, {0x1fea, L"\u03c5"}, {0x1feb, L"\u03c5"}, {0x1fec, L"\u03c1"},
    {0x1fed, L" "}, {0x1fee, L" "}, {0x1fef, L"`"}, {0x1ff2, L"\u03c9\u03b9"}, {0x1ff3, L"\u03c9\u03b9"},
    {0x1ff4, L"\u03c9\u03b9"}, {0x1ff6, L"\u03c9"}, {0x1ff7, L"\u03c9\u03b9"}, {0x1ff8, L"\u03bf"},
    {0x1ff9, L"\u03bf"}, {0x1ffa, L"\u03c9"}, {0x1ffb, L"\u03c9"}, {0x1ffc, L"\u03c9\u03b9"}, {0x1ffd, L" "},
    {0x1ffe, L" "}, {0x2000, L" "}, {0x2001, L" "}, {0x2002, L" "}, {0x2003, L" "}, {0x2004, L" "}, {0x2005, L" "},
    {0x2006, L" "}, {0x2007, L" "}, {0x2008, L" "}, {0x2009, L" "}, {0x200a, L" "}, {0x2011, L"\u2010"},
    {0x2017, L" "}, {0x2024, L"."}, {0x2025, L".."}, {0x2026, L"..."}, {0x202f, L" "}, {0x2033, L"\u2032\u2032"},
    {0x2034, L"\u2032\u2032\u2032"}, {0x2036, L"\u2035\u2035"}, {0x2037, L"\u2035\u2035\u2035"}, {0x203c, L"!!"},
    {0x203e, L" "}, {0x2047, L"??"}, {0x2048, L"?!"}, {0x2049, L"!?"}, {0x2057, L"\u2032\u2032\u2032\u2032"},
    {0x205f, L" "}, {0x20d0, L""}, {0x20d1, L""}, {0x20d2, L""}, {0x20d3, L""}, {0x20d4, L""}, {0x20d5, L""},
    {0x20d6, L""}, {0x20d7, L""}, {0x20d8, L""}, {0x20d9, L""}, {0x20da, L""}, {0x20db, L""}, {0x20dc, L""},
    {0x20e1, L""}, {0x20e5, L""}, {0x20e6, L""}, {0x20e7, L""}, {0x20e8, L""}, {0x20e9, L""}, {0x20ea, L""},
    {0x20eb, L""}, {0x20ec, L""}, {0x20ed, L""}, {0x20ee, L""}, {0x20ef, L""}, {0x20f0, L""}, {0xfb00, L"ff"},
    {0xfb01, L"fi"}, {0xfb02, L"fl"}, {0xfb03, L"ffi"}, {0xfb04, L"ffl"}, {0xfb05, L"st"}, {0xfb06, L"st"},
};

wchar_t ascii_lower(wchar_t c) { return c >= L'A' && c <= L'Z' ? c + 32 : c; }

// str.lower() where SCALES' keys need it: ASCII, Latin-1, Cyrillic
wchar_t lower(wchar_t c) {
  if ((c >= 0xC0 && c <= 0xDE && c != 0xD7) || (c >= 0x410 && c <= 0x42F)) return c + 32;
  if (c >= 0x400 && c <= 0x40F) return c + 80;
  return ascii_lower(c);
}

std::wstring lowered(std::wstring_view s) {
  std::wstring out(s);
  for (wchar_t& c : out) c = lower(c);
  return out;
}

bool is_digit(wchar_t c) { return c >= L'0' && c <= L'9'; }

// Python's re character classes as std::wregex brackets: \s, \d, \w (Latin, Greek, Cyrillic, kana, CJK, Hangul)
const std::wstring S = L"[\t\n\v\f\r\x1c-\x1f \x85\xa0\x1680\x2000-\x200a\x2028\x2029\x202f\x205f\x3000]";
const std::wstring W = L"[0-9A-Za-z_\xaa\xb5\xba\xc0-\xd6\xd8-\xf6\xf8-\x2ff\x370-\x3ff\x400-\x481\x48a-\x52f"
                       L"\x3040-\x30ff\x4e00-\x9fff\xac00-\xd7a3]";

std::wstring escaped(std::wstring_view s) {
  std::wstring out;
  for (wchar_t c : s) {
    if (std::wstring_view(L"\\^$.|?*+()[]{}").find(c) != std::wstring_view::npos) out += L'\\';
    out += c;
  }
  return out;
}

std::wregex rx(const std::wstring& pattern, bool icase = false) {
  return std::wregex(pattern, icase ? std::regex::ECMAScript | std::regex::icase : std::regex::ECMAScript);
}

bool full(const std::wregex& re, const std::wstring& s, std::wsmatch& m) { return std::regex_match(s, m, re); }
bool full(const std::wregex& re, const std::wstring& s) { return std::regex_match(s, re); }

bool found(const std::wregex& re, std::wstring_view s) {
  return std::regex_search(s.begin(), s.end(), re);
}

// re.finditer with a lookbehind before the pattern: each match from the left, its start where `behind` holds, the
// next search from its end
void each(const std::wregex& re, std::wstring_view s, const std::function<bool(size_t)>& behind,
          const std::function<void(const std::match_results<std::wstring_view::const_iterator>&)>& fn) {
  for (size_t p = 0; p <= s.size();) {
    std::match_results<std::wstring_view::const_iterator> m;
    if (behind(p) &&
        std::regex_search(s.begin() + p, s.end(), m, re,
                          std::regex_constants::match_continuous |
                              (p ? std::regex_constants::match_prev_avail : std::regex_constants::match_default))) {
      fn(m);
      p += m.length(0) ? size_t(m.length(0)) : 1;
    } else {
      ++p;
    }
  }
}

const auto anywhere = [](size_t) { return true; };

template <class It>
std::wstring str(const std::sub_match<It>& m) {
  return std::wstring(m.first, m.second);
}

// ---------------------------------------------------------------------------------------------------------------- //
// numbers

struct Currency {
  const wchar_t* name;
  const wchar_t* mark;   // "." / "," the decimal mark its amounts take, "" none (whole units), nullptr both in use
};
constexpr Currency kCurrencies[] = {
    {L"$", L"."},   {L"\xa3", L"."}, {L"\x20b9", L"."}, {L"USD", L"."},   {L"GBP", L"."},   {L"CAD", L"."},
    {L"AUD", L"."}, {L"NZD", L"."},  {L"INR", L"."},    {L"Rs.", L"."},   {L"Rs", L"."},    {L"MXN", L"."},
    {L"CNY", L"."}, {L"RMB", L"."},  {L"\x5143", L"."}, {L"HKD", L"."},   {L"SGD", L"."},   {L"R$", L","},
    {L"BRL", L","}, {L"\x20bd", L","}, {L"RUB", L","},  {L"z\x142", L","}, {L"PLN", L","},  {L"kr", L","},
    {L"SEK", L","}, {L"NOK", L","},  {L"DKK", L","},    {L"\x20ba", L","}, {L"TRY", L","},  {L"\xa5", L""},
    {L"\xffe5", L""}, {L"\x5186", L""}, {L"\x20a9", L""}, {L"\x20ab", L""}, {L"Rp.", L""},  {L"Rp", L""},
    {L"IDR", L""},  {L"JPY", L""},   {L"KRW", L""},     {L"VND", L""},    {L"CLP", L""},    {L"\x20ac", nullptr},
    {L"EUR", nullptr}, {L"CHF", nullptr},
};

const Currency* currency_of(std::wstring_view written) {
  const std::wstring w = lowered(written);
  for (const Currency& c : kCurrencies)
    if (lowered(c.name) == w) return &c;
  return nullptr;
}

// d1's currency alternation: longest first, a name starting with a letter whole (a word boundary before it, no
// letter after it); matched without case
const std::wstring& currency_pattern() {
  static const std::wstring p = [] {
    std::vector<std::wstring> names;
    for (const Currency& c : kCurrencies) names.emplace_back(c.name);
    std::stable_sort(names.begin(), names.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    std::wstring out = L"(?:";
    for (size_t i = 0; i < names.size(); ++i) {
      const wchar_t f = names[i][0];
      const bool word = f < 0x80 && ((f >= L'a' && f <= L'z') || (f >= L'A' && f <= L'Z'));
      out += (i ? L"|" : L"") + (word ? L"\\b" + escaped(names[i]) + L"(?![a-z])" : escaped(names[i]));
    }
    return out + L")";
  }();
  return p;
}

const std::wregex& re_currency() {
  static const std::wregex r = rx(currency_pattern(), true);
  return r;
}

std::vector<std::wstring> currencies_in(std::wstring_view s) {
  std::vector<std::wstring> out;
  each(re_currency(), s, anywhere, [&](const auto& m) { out.push_back(str(m[0])); });
  return out;
}

std::set<std::wstring> currency_marks(std::wstring_view s) {
  std::set<std::wstring> out;
  for (const std::wstring& c : currencies_in(s))
    if (const Currency* k = currency_of(c); k != nullptr && k->mark != nullptr) out.insert(k->mark);
  return out;
}

std::optional<std::wstring> one(const std::set<std::wstring>& values) {
  return values.size() == 1 ? std::optional<std::wstring>(*values.begin()) : std::nullopt;
}

bool not_after_number(std::wstring_view s, size_t p) {
  return p == 0 || !(is_digit(s[p - 1]) || s[p - 1] == L'.' || s[p - 1] == L',');
}

// the decimal mark ("" when amounts have none), from the first evidence that speaks: the span's own currency, the
// document's other numbers, its currencies, a declared locale
std::optional<std::wstring> decimal_mark(std::wstring_view written, std::wstring_view context_in) {
  static const std::wregex decl = rx(L"<\\?[^>]*\\?>");
  const std::wstring context = std::regex_replace(std::wstring(context_in), decl, L"");
  // thousands groups, then a decimal mark that is not the last group's separator (the last group written out per
  // separator: std::regex has no back reference inside a lookahead)
  static const std::wregex grouped = rx(L"[0-9]{1,3}(?:[,. \xa0\x202f'\x2019][0-9]{3})*(?:,[0-9]{3}(\\.)|\\.[0-9]{3}(,)|"
                                        L"[ \xa0\x202f'\x2019][0-9]{3}([.,]))[0-9]+(?![0-9.,])");
  static const std::wregex short_ = rx(L"[0-9]+([.,])[0-9]{1,2}(?![0-9.,])");
  static const std::wregex repeated = rx(L"[0-9]{1,3}(?:([.,])[0-9]{3}){2,}(?![0-9.,])");
  static const std::wregex locale = rx(L"\\b(?:locale|language|lang)[\"']?" + S + L"*[=:]" + S +
                                       L"*[\"']?(en|fr|de|es|it|pt|nl|pl|ru|sv|ja|zh|ko)(?:[-_][a-z]{2})?\\b");
  const std::wstring_view c(context);
  const auto behind = [c](size_t p) { return not_after_number(c, p); };
  std::set<std::wstring> numbers, locales;
  each(grouped, c, behind, [&](const auto& m) { numbers.insert(str(m[1]) + str(m[2]) + str(m[3])); });
  each(short_, c, behind, [&](const auto& m) { numbers.insert(str(m[1])); });
  each(repeated, c, behind, [&](const auto& m) { numbers.insert(str(m[1]) == L"." ? L"," : L"."); });
  std::wstring low(context);
  for (wchar_t& ch : low) ch = lower(ch);
  each(locale, low, anywhere, [&](const auto& m) {
    const std::wstring lang = str(m[1]);
    locales.insert(lang == L"en" || lang == L"ja" || lang == L"zh" || lang == L"ko" ? L"." : L",");
  });
  for (const auto& marks : {currency_marks(written), numbers, currency_marks(context), locales})
    if (!marks.empty()) return one(marks);
  return std::nullopt;
}

std::wstring without(std::wstring s, std::wstring_view chars) {
  std::erase_if(s, [&](wchar_t c) { return chars.find(c) != std::wstring_view::npos; });
  return s;
}

std::wstring replaced(std::wstring s, std::wstring_view from, std::wstring_view to) {
  for (size_t at = 0; (at = s.find(from, at)) != std::wstring::npos; at += to.size()) s.replace(at, from.size(), to);
  return s;
}

// `text`'s number as plain digits and a point: the decimal mark from the evidence, the other mark a complete grouping
// (threes, or India's lakh grouping beside a rupee)
std::optional<std::wstring> digits_of(const std::wstring& text, std::wstring_view written, std::wstring_view context) {
  static const std::wregex numberish = rx(L"[0-9][0-9., '\x2019]*");
  static const std::wregex spaced = rx(L"([0-9]{1,3}(?:[ '\x2019][0-9]{3})+)([.,][0-9]+)?");
  static const std::wregex lakh = rx(L"[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}(?:\\.[0-9]+)?");
  static const std::wregex rupee = rx(L"\x20b9|\\bINR\\b|\\bRs\\b|lakh|crore", true);
  if (!full(numberish, text)) return std::nullopt;
  if (text.find_first_of(L" '\x2019") != std::wstring::npos) {
    std::wsmatch m;
    if (!full(spaced, text, m)) return std::nullopt;
    return digits_of(without(str(m[1]), L" '\x2019") + (m[2].matched ? str(m[2]) : L""), written, context);
  }
  if (full(lakh, text) && found(rupee, std::wstring(written) + L"\n" + std::wstring(context))) return without(text, L",");
  const bool dot = text.find(L'.') != std::wstring::npos, comma = text.find(L',') != std::wstring::npos;
  if (dot && comma) {
    const bool point_dot = text.rfind(L'.') > text.rfind(L',');
    const std::wstring point = point_dot ? L"." : L",", group = point_dot ? L"," : L".";
    if (!full(rx(L"[0-9]{1,3}(?:" + escaped(group) + L"[0-9]{3})+" + escaped(point) + L"[0-9]+"), text))
      return std::nullopt;
    return replaced(replaced(text, group, L""), point, L".");
  }
  if (!dot && !comma) return text;
  const wchar_t mark = dot ? L'.' : L',';
  std::vector<std::wstring> parts(1);
  for (wchar_t c : text) {
    if (c == mark) parts.emplace_back();
    else parts.back() += c;
  }
  if (std::ranges::any_of(parts, [](const auto& p) { return p.empty(); })) return std::nullopt;
  const std::optional<std::wstring> point = decimal_mark(written, context);
  if (parts.size() > 2 || (point && *point != std::wstring(1, mark))) {
    if (parts[0].size() < 1 || parts[0].size() > 3 ||
        !std::all_of(parts.begin() + 1, parts.end(), [](const auto& p) { return p.size() == 3; }))
      return std::nullopt;
    std::wstring joined;
    for (const auto& p : parts) joined += p;
    return joined;
  }
  if (!point && parts[1].size() == 3 && parts[0].size() <= 3) return std::nullopt;   // 1,250: unsettled
  return parts[0] + L"." + parts[1];
}

// Decimal(sign + digits) * 10^shift as Python's int (integral) or float
nlohmann::ordered_json decimal(bool negative, const std::wstring& digits, int shift) {
  const size_t dot = digits.find(L'.');
  std::string whole = narrow(digits.substr(0, dot)), frac = dot == std::wstring::npos ? "" : narrow(digits.substr(dot + 1));
  for (int i = 0; i < shift; ++i) {
    whole += frac.empty() ? '0' : frac[0];
    if (!frac.empty()) frac.erase(0, 1);
  }
  whole.erase(0, std::min(whole.find_first_not_of('0'), whole.size()));
  if (frac.find_first_not_of('0') == std::string::npos) {
    if (whole.empty()) return 0;
    if (whole.size() <= 18) return negative ? -std::stoll(whole) : std::stoll(whole);
    return std::strtod(((negative ? "-" : "") + whole).c_str(), nullptr);   // past int64: Python's int, here a float
  }
  return std::strtod(((negative ? "-" : "") + (whole.empty() ? "0" : whole) + "." + frac).c_str(), nullptr);
}

const std::map<std::wstring, int>& scales() {   // the power of ten; 0: no scale (German "Billion")
  static const std::map<std::wstring, int> s = {
      {L"thousand", 3},  {L"mil", 3},       {L"tausend", 3},    {L"\x442\x44b\x441", 3}, {L"\x5343", 3},
      {L"\x4e07", 4},    {L"\x842c", 4},    {L"lakh", 5},       {L"lakhs", 5},     {L"crore", 7},
      {L"crores", 7},    {L"million", 6},   {L"millions", 6},   {L"mio", 6},       {L"mln", 6},
      {L"mill\xf3n", 6}, {L"millones", 6},  {L"milh\xe3o", 6},  {L"milh\xf5" L"es", 6}, {L"milione", 6},
      {L"milioni", 6},   {L"\x43c\x43b\x43d", 6}, {L"\x4ebf", 8}, {L"\x5104", 8},    {L"billion", 9},
      {L"billions", 9},  {L"milliard", 9},  {L"milliards", 9},  {L"milliarde", 9}, {L"milliarden", 9},
      {L"mrd", 9},       {L"miliardo", 9},  {L"miliardi", 9},   {L"\x43c\x43b\x440\x434", 9}, {L"trillion", 12},
  };
  return s;
}

}  // namespace

std::optional<std::wstring> written_unit(std::wstring_view text) {
  const std::wstring t = rstrip(text);
  if (!t.empty() && t.back() == L'%') return L"%";
  const std::vector<std::wstring> markers = currencies_in(text);
  if (markers.size() != 1) return std::nullopt;
  return currency_of(markers[0])->name;
}

nlohmann::ordered_json parse_number(std::wstring_view text_in, std::wstring_view context_in,
                                    const std::optional<std::wstring>& unit) {
  std::wstring context(context_in);
  if (unit && !unit->empty() && full(re_currency(), strip(*unit))) context += L"\n" + *unit;
  const std::wstring written(text_in);
  std::wstring text = replaced(replaced(replaced(strip(text_in), L"\x2212", L"-"), L"\xa0", L" "), L"\x202f", L" ");
  if (!text.empty() && text.back() == L'%') text.pop_back();
  text = rstrip(text);
  const bool negative = !text.empty() && text.front() == L'(' && text.back() == L')';
  if (negative) text = strip(text.substr(1, text.size() >= 2 ? text.size() - 2 : 0));
  static const std::wregex around = rx(L"(" + currency_pattern() + L")" + S + L"*([^\n]*)|([^\n]*?)" + S + L"*(" +
                                           currency_pattern() + L")", true);
  bool currency = false;
  std::wstring sign;
  for (int round = 0; round < 2; ++round) {   // one currency and one sign, in either order
    std::wsmatch m;
    if (!currency && full(around, text, m)) {
      currency = true;
      text = strip(m[1].matched ? str(m[2]) : str(m[3]));
    }
    if (sign.empty() && !text.empty() && (text[0] == L'-' || text[0] == L'+')) {
      sign = text.substr(0, 1);
      text = strip(text.substr(1));
    }
  }
  if (negative && !sign.empty()) return nullptr;
  int shift = 0;
  static const std::wregex scale_word = [] {
    std::vector<std::wstring> names;
    for (const auto& [k, v] : scales()) names.push_back(k);
    std::stable_sort(names.begin(), names.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    std::wstring alt;
    for (const auto& n : names) alt += (alt.empty() ? L"" : L"|") + escaped(n);
    return rx(S + L"*(" + alt + L")\\.?$", true);
  }();
  static const std::wregex counted = rx(L"\\b(?:money|price|invoice|revenue|cost|count|quantity|population|people|"
                                        L"items|units|users|downloads)\\b", true);
  std::wsmatch word;
  const std::wstring scanned = text;
  const size_t n = text.size();
  const bool bn = n >= 3 && lowered(text.substr(n - 2)) == L"bn" && is_digit(text[n - 3]);
  const bool kmb = !bn && n >= 2 && std::wstring_view(L"kKmMbB").find(text[n - 1]) != std::wstring_view::npos &&
                   is_digit(text[n - 2]);
  if (std::regex_search(scanned, word, scale_word)) {
    shift = str(word[1]) == L"Billion" ? 0 : scales().at(lowered(str(word[1])));
    if (shift == 0) return nullptr;
    text = text.substr(0, size_t(word.position(0)));
  } else if (bn || kmb) {
    if (!found(re_currency(), written + L"\n" + context) && !found(counted, context)) return nullptr;
    const wchar_t s = ascii_lower(text[n - (bn ? 2 : 1)]);
    shift = s == L'k' ? 3 : s == L'm' ? 6 : 9;
    text = text.substr(0, n - (bn ? 2 : 1));
  }
  const std::optional<std::wstring> digits = digits_of(text, written, context);
  if (!digits) return nullptr;
  return decimal(negative || sign == L"-", *digits, shift);
}

// ---------------------------------------------------------------------------------------------------------------- //
// dates

namespace {

const std::map<std::wstring, int>& months() {
  static const std::map<std::wstring, int> m = [] {
    const wchar_t* names[12] = {
        L"january janvier januar enero gennaio janeiro januari stycznia styczen \x44f\x43d\x432\x430\x440\x44f",
        L"february fevrier februar febrero febbraio fevereiro februari lutego luty \x444\x435\x432\x440\x430\x43b\x44f",
        L"march mars marz marzo marco maart marca \x43c\x430\x440\x442\x430",
        L"april avril abril aprile kwietnia kwiecien \x430\x43f\x440\x435\x43b\x44f",
        L"may mai mayo maggio maio mei maj maja \x43c\x430\x44f",
        L"june juin juni junio giugno junho czerwca czerwiec \x438\x44e\x43d\x44f",
        L"july juillet juli julio luglio julho lipca lipiec \x438\x44e\x43b\x44f",
        L"august aout agosto augustus augusti sierpnia sierpien \x430\x432\x433\x443\x441\x442\x430",
        (L"september septembre septiembre settembre setembro wrzesnia wrzesien "
         L"\x441\x435\x43d\x442\x44f\x431\x440\x44f"),
        L"october octobre oktober octubre ottobre outubro pazdziernika pazdziernik \x43e\x43a\x442\x44f\x431\x440\x44f",
        L"november novembre noviembre novembro listopada listopad \x43d\x43e\x44f\x431\x440\x44f",
        L"december decembre dezember diciembre dicembre dezembro grudnia grudzien \x434\x435\x43a\x430\x431\x440\x44f",
    };
    std::map<std::wstring, int> out;
    std::map<std::wstring, std::set<int>> abbreviations;
    for (int month = 1; month <= 12; ++month) {
      std::wstring rest = names[month - 1];
      for (size_t a = 0; a < rest.size();) {
        const size_t b = std::min(rest.find(L' ', a), rest.size());
        const std::wstring name = rest.substr(a, b - a);
        out[name] = month;
        abbreviations[name.substr(0, 3)].insert(month);
        a = b + 1;
      }
    }
    for (const auto& [name, set] : abbreviations)
      if (set.size() == 1) out[name] = *set.begin();
    out[L"janv"] = 1, out[L"fevr"] = 2, out[L"juil"] = 7, out[L"sept"] = 9;
    return out;
  }();
  return m;
}

bool weekday(const std::wstring& w) {
  static const std::set<std::wstring> days = [] {
    const std::wstring all =
        L"monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun "
        L"lundi mardi mercredi jeudi vendredi samedi dimanche montag dienstag mittwoch donnerstag freitag samstag "
        L"sonntag lunes martes miercoles jueves viernes sabado domingo lunedi martedi mercoledi giovedi venerdi "
        L"sabato domenica segunda terca quarta quinta sexta";
    std::set<std::wstring> out;
    for (size_t a = 0; a < all.size();) {
      const size_t b = std::min(all.find(L' ', a), all.size());
      out.insert(all.substr(a, b - a));
      a = b + 1;
    }
    return out;
  }();
  return days.contains(w);
}

bool valid_date(long y, long m, long d) {
  if (y < 1 || y > 9999 || m < 1 || m > 12 || d < 1) return false;
  static constexpr int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  const bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
  return d <= kDays[m - 1] + (m == 2 && leap ? 1 : 0);
}

std::string iso(long y, long m, long d) {
  char b[16];
  std::snprintf(b, sizeof b, "%04ld-%02ld-%02ld", y, m, d);
  return b;
}

long number(const std::wstring& digits) { return digits.size() > 9 ? -1 : std::stol(narrow(digits)); }

const std::wstring& month_alternation() {
  static const std::wstring alt = [] {
    std::vector<std::wstring> names;
    for (const auto& [k, v] : months()) names.push_back(k);
    std::stable_sort(names.begin(), names.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    std::wstring out;
    for (const auto& n : names) out += (out.empty() ? L"" : L"|") + n;
    return out;
  }();
  return alt;
}

const std::wregex& re_numeric_date() {
  static const std::wregex r = rx(L"([0-9]{1,4})([/.\\-])([0-9]{1,2})\\2([0-9]{2,4})(?![0-9])");
  return r;
}

const std::wregex& re_word_date() {   // in folded text: 20 octobre 2026
  static const std::wregex r = rx(L"\\b(?:[0-9]{1,2}" + W + L"*[ .]+(?:de" + S + L"+)?(?:" + month_alternation() +
                                  L")[ ,.]+(?:de" + S + L"+)?[0-9]{4}|(?:" + month_alternation() + L")[ .]+[0-9]{1,2}" +
                                  W + L"*[ ,.]+[0-9]{4})\\b");
  return r;
}

bool after_non_digit(std::wstring_view s, size_t p) { return p == 0 || !is_digit(s[p - 1]); }

// the declared format or locale first, then the state's other unambiguous numeric dates; conflicts stay unresolved
std::optional<std::wstring> date_order(std::wstring_view context, std::wstring_view folded) {
  const std::wstring day = L"(?:dd?|jj?|tt?|gg?|day|jour|tag|dia|giorno)", month = L"(?:mm?|month|mois|monat|mes|mese)",
                     year = L"(?:yy(?:yy)?|aa(?:aa)?|jj(?:jj)?|year|annee|jahr|ano|anno)";
  const std::wstring sep = S + L"*[/.\\-]" + S + L"*";
  static const std::wregex dmy = rx(L"\\b" + day + sep + month + sep + year + L"\\b"),
                           mdy = rx(L"\\b" + month + sep + day + sep + year + L"\\b");
  std::set<std::wstring> explicit_;
  if (found(dmy, folded)) explicit_.insert(L"dmy");
  if (found(mdy, folded)) explicit_.insert(L"mdy");
  if (!explicit_.empty()) return one(explicit_);
  static const std::wregex locale = rx(L"\\b(?:locale|language|lang|langue|sprache|idioma|lingua)[\"']?" + S + L"*[=:]" +
                                       S + L"*[\"']?(en(?:[-_](?:us|gb|au|ca))?|fr(?:[-_]fr)?|de(?:[-_]de)?|"
                                       L"es(?:[-_]es)?|it(?:[-_]it)?)\\b");
  std::set<std::wstring> locales;
  each(locale, folded, anywhere, [&](const auto& m) {
    const std::wstring l = replaced(str(m[1]), L"_", L"-");
    locales.insert(l == L"en" || l == L"en-us" ? L"mdy" : L"dmy");
  });
  if (!locales.empty()) return one(locales);
  std::set<std::wstring> orders;
  each(re_numeric_date(), context, [context](size_t p) { return after_non_digit(context, p); }, [&](const auto& m) {
    const long a = number(str(m[1])), b = number(str(m[3])), y = number(str(m[4]));
    if (m[4].length() != 4 || a > 31 || b > 31 || a < 1 || b < 1) return;
    if (valid_date(y, b, a) && (a > 12) != (b > 12)) orders.insert(L"dmy");
    if (valid_date(y, a, b) && (a > 12) != (b > 12)) orders.insert(L"mdy");
  });
  return one(orders);
}

struct Dates {
  std::wstring_view context;
  std::optional<std::wstring> folded_;
  std::optional<std::optional<std::wstring>> order_;
  const std::wstring& folded() {
    if (!folded_) folded_ = fold(context);
    return *folded_;
  }
  const std::optional<std::wstring>& order() {
    if (!order_) order_ = date_order(context, folded());
    return *order_;
  }

  // (year, month, day) for a/b/year: day first, month first, or the one the context's order says
  std::vector<std::array<long, 3>> candidates(long year, long a, long b) {
    const std::array<long, 3> dmy{year, b, a}, mdy{year, a, b};
    if (!order()) return {dmy, mdy};
    return {*order() == L"dmy" ? dmy : mdy};
  }

  std::pair<std::optional<std::string>, bool> parse(std::wstring_view text_in) {
    const std::wstring text = strip(text_in);
    if (text.empty()) return {std::nullopt, false};
    static const std::wregex timed = rx(L"([^\n]+?)[T" + S.substr(1, S.size() - 2) + L"]+([0-9]{1,2}:[0-9]{2}(?::[0-9]{2}"
                                        L"(?:\\.[0-9]+)?)?(?:Z|[+\\-][0-9]{2}:[0-9]{2})?)");
    std::wsmatch m;
    if (full(timed, text, m)) {
      const std::wstring date_part = str(m[1]), clock = str(m[2]);
      auto [date, ambiguous] = parse(date_part);
      if (!date) return {std::nullopt, ambiguous};
      return {with_clock(*date, clock), false};
    }
    if (full(re_numeric_date(), text, m)) {
      const std::wstring g1 = str(m[1]), g4 = str(m[4]);
      const long a = number(g1), b = number(str(m[3])), c = number(g4);
      std::vector<std::array<long, 3>> cands;
      if (g1.size() == 4) {
        cands = {{a, b, c}};
      } else if (g4.size() == 4) {
        cands = candidates(c, a, b);
      } else {
        if (g4.size() != 2) return {std::nullopt, false};   // a century is never invented
        std::vector<std::wstring> complete;
        each(re_numeric_date(), context, [this](size_t p) { return after_non_digit(context, p); }, [&](const auto& n) {
          if (n[1].length() == 4 || n[4].length() == 4) complete.push_back(str(n[0]));
        });
        const std::wstring folded_context = folded();
        each(re_word_date(), folded_context, anywhere, [&](const auto& n) { complete.push_back(str(n[0])); });
        std::set<long> centuries;
        for (const std::wstring& cand : complete) {
          const auto [value, ambiguous] = parse(cand);
          if (value && !ambiguous) centuries.insert(std::stol(value->substr(0, 4)) / 100 * 100);
        }
        if (centuries.size() != 1) return {std::nullopt, false};
        cands = candidates(*centuries.begin() + c, a, b);
      }
      std::set<std::string> values;
      for (const auto& [y, mo, d] : cands)
        if (valid_date(y, mo, d)) values.insert(iso(y, mo, d));
      if (values.size() > 1) return {std::nullopt, true};
      return {values.empty() ? std::nullopt : std::optional<std::string>(*values.begin()), false};
    }
    static const std::wregex cjk = rx(L"([0-9]{4})" + S + L"*[\x5e74\xb144]" + S + L"*([0-9]{1,2})" + S +
                                      L"*[\x6708\xc6d4]" + S + L"*([0-9]{1,2})" + S + L"*[\x65e5\xc77c]");
    if (full(cjk, text, m)) {
      const long y = number(str(m[1])), mo = number(str(m[2])), d = number(str(m[3]));
      return {valid_date(y, mo, d) ? std::optional<std::string>(iso(y, mo, d)) : std::nullopt, false};
    }
    std::wstring words = fold(text);
    static const std::wregex ordinal = rx(L"(?:st|nd|rd|th|er)\\b"), degree = rx(L"\\.?(?:o|a|\xb0)\\b"),
                             filler = rx(L"\\b(?:de|of|the|le|el|il|den)\\b");
    words = after_digit_removed(words, ordinal);
    words = after_digit_removed(words, degree);
    words = std::regex_replace(words, filler, L" ");
    for (wchar_t& ch : words)
      if (ch == L',' || ch == L'.') ch = L' ';
    std::vector<std::wstring> split;
    for (size_t a = 0; a < words.size();) {
      while (a < words.size() && is_space(words[a])) ++a;
      size_t b = a;
      while (b < words.size() && !is_space(words[b])) ++b;
      if (b > a) split.push_back(words.substr(a, b - a));
      a = b;
    }
    if (!split.empty()) {
      std::wstring first = split[0];
      if (first.ends_with(L"-feira")) first.resize(first.size() - 6);
      if (weekday(first)) split.erase(split.begin());   // Tue, 20 Oct 2026; segunda-feira, 20 de ...
    }
    if (split.size() != 3) return {std::nullopt, false};
    std::wstring day, year;
    int month = 0;
    if (months().contains(split[0])) {
      month = months().at(split[0]), day = split[1], year = split[2];
    } else if (months().contains(split[1])) {
      day = split[0], month = months().at(split[1]), year = split[2];
    } else {
      return {std::nullopt, false};
    }
    const auto digits = [](const std::wstring& s) { return !s.empty() && std::ranges::all_of(s, is_digit); };
    if (!digits(day) || !digits(year) || year.size() != 4) return {std::nullopt, false};
    const long y = number(year), d = number(day);
    return {valid_date(y, month, d) ? std::optional<std::string>(iso(y, month, d)) : std::nullopt, false};
  }

  // re.sub of a pattern behind a digit (a lookbehind), from the left
  static std::wstring after_digit_removed(const std::wstring& s, const std::wregex& re) {
    std::wstring out;
    for (size_t p = 0; p < s.size();) {
      std::wsmatch m;
      if (p > 0 && is_digit(s[p - 1]) &&
          std::regex_search(s.begin() + long(p), s.end(), m, re,
                            std::regex_constants::match_continuous | std::regex_constants::match_prev_avail) &&
          m.length(0) > 0) {
        p += size_t(m.length(0));
        continue;
      }
      out += s[p++];
    }
    return out;
  }

  // datetime.fromisoformat(date + "T" + clock).isoformat(): the written time and offset kept, none invented
  static std::optional<std::string> with_clock(const std::string& date, const std::wstring& clock_in) {
    std::string clock = narrow(clock_in);
    if (clock[1] == ':') clock = "0" + clock;
    if (date.size() != 10) return std::nullopt;
    const int h = std::stoi(clock.substr(0, 2)), mi = std::stoi(clock.substr(3, 2));
    size_t at = 5;
    int s = 0;
    long micro = 0;
    if (at < clock.size() && clock[at] == ':') {
      s = std::stoi(clock.substr(at + 1, 2));
      at += 3;
      if (at < clock.size() && clock[at] == '.') {
        size_t e = at + 1;
        while (e < clock.size() && std::isdigit(static_cast<unsigned char>(clock[e]))) ++e;
        std::string f = clock.substr(at + 1, std::min<size_t>(e - at - 1, 6));
        f.resize(6, '0');
        micro = std::stol(f);
        at = e;
      }
    }
    if (h > 23 || mi > 59 || s > 59) return std::nullopt;
    char b[48];
    std::snprintf(b, sizeof b, "%sT%02d:%02d:%02d", date.c_str(), h, mi, s);
    std::string out = b;
    if (micro != 0) {
      std::snprintf(b, sizeof b, ".%06ld", micro);
      out += b;
    }
    if (at < clock.size()) {
      if (clock[at] == 'Z') return out + "+00:00";
      const int oh = std::stoi(clock.substr(at + 1, 2)), om = std::stoi(clock.substr(at + 4, 2));
      if (oh > 23 || om > 59) return std::nullopt;
      if (oh == 0 && om == 0) return out + "+00:00";
      out += clock.substr(at, 6);
    }
    return out;
  }
};

}  // namespace

std::wstring fold(std::wstring_view s) {
  std::wstring out;
  out.reserve(s.size());
  for (wchar_t c : s) {
    if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;
    if (c < 0x80) {
      out += ascii_lower(c);
      continue;
    }
    const auto* f = std::lower_bound(std::begin(kFold), std::end(kFold), uint32_t(c),
                                     [](const Fold& e, uint32_t v) { return e.cp < v; });
    if (f != std::end(kFold) && f->cp == uint32_t(c)) out += f->to;
    else out += c;
  }
  return out;
}

std::pair<std::optional<std::string>, bool> parse_date(std::wstring_view text, std::wstring_view context) {
  Dates d{context, {}, {}};
  return d.parse(text);
}

}  // namespace runtime::lfm3
