# Host-side image decoding and preprocessing for the vision tower: no device code.
add_library(b70_vision STATIC image.cc inkling_image.cc)
target_include_directories(b70_vision PUBLIC ${CMAKE_SOURCE_DIR}/src)
# libwebp decodes WebP input: PIL decodes it with the same library, so the pixels are the ones load_image gets.
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp)
target_link_libraries(b70_vision PRIVATE b70_third_party_stb PkgConfig::WEBP)
