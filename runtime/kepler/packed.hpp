// K80-LAYERLAB native packed reference primitives. Not ggml dispatch.
// Byte layouts follow the project's existing runtime/reference.cpp contract.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <cmath>

#ifdef __CUDACC__
#define LAB_HD __host__ __device__
#else
#define LAB_HD
#endif

namespace layerlab::kepler {
enum class Format : uint32_t { q8_0, q4_k, q5_k, q6_k };
enum class Status : uint32_t { ok, bad_shape, invalid_slot, nonfinite };
struct Layout { size_t elements, bytes; };
constexpr size_t lanes = 128;

// Explicit bounds and byte decoding: no alignment or native half intrinsics.
LAB_HD inline Layout layout(Format f) {
    switch (f) {
    case Format::q8_0: return {32,34};
    case Format::q4_k: return {256,144};
    case Format::q5_k: return {256,176};
    case Format::q6_k: return {256,210};
    }
    return {0,0};
}
LAB_HD inline bool finite(float x) { return x <= FLT_MAX && x >= -FLT_MAX; }
LAB_HD inline int signed_byte(uint8_t b) { return b < 128 ? int(b) : int(b)-256; }
LAB_HD inline bool half(const uint8_t* p, float& result) {
    const unsigned bits = unsigned(p[0]) | (unsigned(p[1]) << 8U);
    const int e = int((bits >> 10U) & 31U);
    const unsigned m = bits & 1023U;
    if (e == 31) return false;
    const float mag = e ? ::ldexpf(float(1024U + m), e-25) : ::ldexpf(float(m), -24);
    result = (bits & 0x8000U) ? -mag : mag;
    return true;
}
LAB_HD inline bool element(Format f, const uint8_t* b, size_t i, float& value) {
    float d = 0, m = 0;
    switch (f) {
    case Format::q8_0:
        if (i >= 32 || !half(b,d)) return false;
        value = d * signed_byte(b[2+i]);
        break;
    case Format::q4_k:
    case Format::q5_k: {
        if (i >= 256 || !half(b,d) || !half(b+2,m)) return false;
        const size_t g = i / 32, k = i % 32;
        const auto* s = b+4;
        const int sc = g < 4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
        const int mn = g < 4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
        const size_t lo = f == Format::q5_k ? 48 : 16;
        int q = (b[lo+32*(g/2)+k]>>(4*(g%2)))&15;
        if (f == Format::q5_k) q += 16*((b[16+k]>>g)&1);
        value = d*float(sc*q)-m*float(mn);
        break;
    }
    case Format::q6_k: {
        if (i >= 256 || !half(b+208,d)) return false;
        const size_t h=i/128, j=i%128, g=j/32, k=j%32;
        const int lo=(b[64*h+32*(g%2)+k]>>(4*(g/2)))&15;
        const int hi=(b[128+32*h+k]>>(2*g))&3;
        value=d*float(signed_byte(b[192+i/16])*(lo+16*hi-32));
        break;
    }
    default: return false;
    }
    return finite(value);
}

// One token, homogeneous tensor shape/format, locally resident packed slots.
// Slots are local indices, not router/global expert IDs. Route order is kept.
struct Shape {
    Format format;
    size_t slots, rows, cols, routes;
    bool route_inputs = false; // for each selected expert's gated/down input
};
struct Extents {
    size_t weights_bytes, input_elements, route_elements, output_elements, status_elements;
};
struct Sizes { size_t row_bytes, slot_bytes, weight_bytes, output_elements, input_elements; };
inline bool checked_product(size_t a,size_t b,size_t& out) {
    if (b && a > SIZE_MAX/b) return false;
    out=a*b;
    return true;
}
inline bool sizes(Shape s, Sizes& n) {
    const auto l=layout(s.format);
    if (!l.elements || !s.slots || s.slots > UINT32_MAX ||
        !s.rows || !s.cols || !s.routes || s.cols % l.elements) return false;
    if (!checked_product(s.cols/l.elements,l.bytes,n.row_bytes) ||
        !checked_product(s.rows,n.row_bytes,n.slot_bytes) ||
        !checked_product(s.slots,n.slot_bytes,n.weight_bytes) ||
        !checked_product(s.rows,s.routes,n.output_elements) ||
        !checked_product(s.cols,s.route_inputs?s.routes:1,n.input_elements)) return false;
    // GK210 grid.x <= 2^31-1. Also avoid byte-size overflow for caller buffers.
    return n.output_elements <= 2147483647ULL &&
        n.input_elements <= (SIZE_MAX/sizeof(float)) && s.routes <= (SIZE_MAX/sizeof(uint32_t)) &&
        n.output_elements <= SIZE_MAX/sizeof(float) &&
        n.output_elements <= SIZE_MAX/sizeof(Status);
}
inline bool exact_extents(Shape s, Extents e, Sizes& n) {
    return sizes(s,n) && e.weights_bytes==n.weight_bytes &&
        e.input_elements==n.input_elements && e.route_elements==s.routes &&
        e.output_elements==n.output_elements && e.status_elements==n.output_elements;
}

// Reference thread partial: each input element accessed once per row and route.
// Same accumulation and reduction ordering on CPU and GPU. Invalid numeric
// input has explicit per-output status; never treat a zero result as success.
LAB_HD inline Status partial(Format f,const uint8_t* row,const float* x,
                            size_t cols,size_t lane,float& z) {
    z=0;
    const auto l=layout(f);
    for (size_t i=lane; i<cols; i+=lanes) {
        float w=0;
        if (!finite(x[i]) || !element(f,row+(i/l.elements)*l.bytes,i%l.elements,w))
            return Status::nonfinite;
        const float prod=w*x[i];
        if (!finite(prod)) return Status::nonfinite;
        z+=prod;
        if (!finite(z)) return Status::nonfinite;
    }
    return Status::ok;
}
LAB_HD inline Status combine(Status a,Status b,float& left,float right) {
    if (a!=Status::ok) return a;
    if (b!=Status::ok) return b;
    left+=right;
    return finite(left)?Status::ok:Status::nonfinite;
}

// Whole output buffer is untouched on shape refusal; individual invalid route
// or numeric outputs are zero and non-ok. Status must be checked before use.
inline Status cpu_dispatch(Shape s, Extents e, const uint8_t* weights,
                           const float* input,const uint32_t* slots,
                           float* output,Status* statuses) {
    Sizes n{};
    if (!exact_extents(s,e,n) || !weights || !input || !slots || !output || !statuses)
        return Status::bad_shape;
    for (size_t r=0; r<s.routes; ++r) for(size_t row=0;row<s.rows;++row) {
        const size_t out=r*s.rows+row;
        if(slots[r]>=s.slots) {
            output[out]=0; statuses[out]=Status::invalid_slot; continue;
        }
        const uint8_t* base=weights+size_t(slots[r])*n.slot_bytes+row*n.row_bytes;
        const float* x=input+(s.route_inputs?r*s.cols:0);
        float sums[lanes]{}; Status st[lanes]{};
        for(size_t t=0;t<lanes;++t) st[t]=partial(s.format,base,x,s.cols,t,sums[t]);
        for(size_t stride=lanes/2;stride;stride/=2)
            for(size_t t=0;t<stride;++t) st[t]=combine(st[t],st[t+stride],sums[t],sums[t+stride]);
        statuses[out]=st[0]; output[out]=st[0]==Status::ok?sums[0]:0;
    }
    return Status::ok; // launch/shape only; examine every row status
}
}
#undef LAB_HD
