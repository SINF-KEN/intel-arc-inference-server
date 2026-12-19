// A libwebp.so.7 that holds none of libwebp's symbols: hostile_image_test_no_webp puts it first on the library path, so
// the server's decoder finds a library by the name and none of the calls it needs - a server without libwebp7.
extern "C" {
int b70_webp_stub = 0;
}
