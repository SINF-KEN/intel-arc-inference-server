# Host-side audio input for d1-Omni-2B's audio encoder: clip decoding (WAV; MP3 and FLAC through dr_libs), d1's
# resampler, the log-mel front end. No device code.
add_library(b70_audio STATIC decode.cc resample.cc log_mel.cc dr_libs.cc)
target_include_directories(b70_audio PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_audio PRIVATE b70_third_party_dr_libs)
