// CPU-only adapter for NumPy. No engine forward pass or activation quantization.
#include "../src/hy41_gguf.hpp"

extern "C" int unpack_rows(const uint8_t* data, size_t bytes, uint32_t type, int cols, int rows, float* dst) {
    try {
        q4e::GTensor t;
        t.data = data;
        t.nbytes = bytes;
        t.type = type;
        t.ne[0] = cols;
        if (cols % q4e::gtype_info(type).block || t.row_bytes() * rows != bytes) return -1;
        for (int r = 0; r < rows; ++r) hy41::iq::row(t, r, dst + size_t(r) * cols);
        return 0;
    } catch (const std::exception&) { return -1; }
}
