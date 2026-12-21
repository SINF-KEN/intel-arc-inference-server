// dr_mp3's and dr_flac's implementations (third_party/dr_libs), memory input only.
#define DR_MP3_NO_STDIO
#define DR_MP3_IMPLEMENTATION
#include "dr_libs/dr_mp3.h"

#define DR_FLAC_NO_STDIO
#define DR_FLAC_NO_OGG
#define DR_FLAC_IMPLEMENTATION
#include "dr_libs/dr_flac.h"
