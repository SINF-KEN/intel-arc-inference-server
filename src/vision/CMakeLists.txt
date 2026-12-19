# Host-side image decoding and preprocessing for the vision tower: no device code.
add_library(b70_vision STATIC image.cc inkling_image.cc)
target_include_directories(b70_vision PUBLIC ${CMAKE_SOURCE_DIR}/src)
# libwebp decodes WebP input (PIL decodes it with the same library, so the pixels are the ones load_image gets). It is
# opened at run time (libwebp.so.7, dlopen): the build needs neither its headers nor the library, and a server without
# it refuses WebP images alone.
target_link_libraries(b70_vision PRIVATE b70_third_party_stb ${CMAKE_DL_LIBS})
