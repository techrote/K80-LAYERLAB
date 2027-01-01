#pragma once
#include "packed.hpp"

namespace layerlab::kepler {
constexpr size_t warp_lanes=32, row_warps=4;
// All strides are positive except shared input's stride must be zero.
// Quantized last blocks are physically complete (even for a logical tail).
// Exact extent ends at the last required value, not the next padded stride.
struct StridedShape {
    Format format;
    size_t slots,rows,cols,routes;
    size_t row_stride_bytes,slot_stride_bytes,input_stride_elements;
    bool route_inputs=false;
};
struct StridedSizes {
    size_t block_count,row_bytes,slot_span,weight_span,input_span,outputs;
};
inline bool checked_add(size_t a,size_t b,size_t& result) {
    if(a>SIZE_MAX-b)return false;
    result=a+b;return true;
}
inline bool strided_sizes(StridedShape s,StridedSizes& n) {
    const auto l=layout(s.format);
    if(!l.elements||!s.slots||s.slots>UINT32_MAX||!s.rows||!s.cols||!s.routes)
        return false;
    n.block_count=s.cols/l.elements+(s.cols%l.elements!=0);
    size_t prefix=0;
    if(!checked_product(n.block_count,l.bytes,n.row_bytes)||
       s.row_stride_bytes<n.row_bytes||
       !checked_product(s.rows-1,s.row_stride_bytes,prefix)||
       !checked_add(prefix,n.row_bytes,n.slot_span)||
       s.slot_stride_bytes<n.slot_span||
       !checked_product(s.slots-1,s.slot_stride_bytes,prefix)||
       !checked_add(prefix,n.slot_span,n.weight_span))return false;
    if(s.route_inputs) {
        if(s.input_stride_elements<s.cols||
           !checked_product(s.routes-1,s.input_stride_elements,prefix)||
           !checked_add(prefix,s.cols,n.input_span))return false;
    } else {
        if(s.input_stride_elements!=0)return false;
        n.input_span=s.cols;
    }
    return checked_product(s.routes,s.rows,n.outputs)&&
        n.outputs<=2147483647ULL&&n.outputs<=SIZE_MAX/sizeof(float)&&
        n.outputs<=SIZE_MAX/sizeof(Status)&&n.input_span<=SIZE_MAX/sizeof(float)&&
        s.routes<=SIZE_MAX/sizeof(uint32_t);
}
inline bool strided_extents(StridedShape s,Extents e,StridedSizes& n) {
    return strided_sizes(s,n)&&e.weights_bytes==n.weight_span&&
        e.input_elements==n.input_span&&e.route_elements==s.routes&&
        e.output_elements==n.outputs&&e.status_elements==n.outputs;
}
// CPU warp-order witness, with independent scalar expected values in tests.
// A failed preflight changes no outputs; individual bad routes/numbers emit
// zero and explicit status. NaN/Inf in stride gaps or logical tails is ignored.
inline Status cpu_strided(StridedShape s,Extents e,const uint8_t* weights,
    const float* input,const uint32_t* slots,float* output,Status* statuses) {
    StridedSizes n{};
    if(!strided_extents(s,e,n)||!weights||!input||!slots||!output||!statuses)
        return Status::bad_shape;
    const auto l=layout(s.format);
    for(size_t r=0;r<s.routes;++r)for(size_t row=0;row<s.rows;++row){
        const size_t o=r*s.rows+row;
        if(slots[r]>=s.slots){output[o]=0;statuses[o]=Status::invalid_slot;continue;}
        const auto* base=weights+size_t(slots[r])*s.slot_stride_bytes+row*s.row_stride_bytes;
        const auto* x=input+(s.route_inputs?r*s.input_stride_elements:0);
        float sum[warp_lanes]{};Status st[warp_lanes]{};
        for(size_t lane=0;lane<warp_lanes;++lane)for(size_t i=lane;i<s.cols;i+=warp_lanes){
            float w=0;
            if(!finite(x[i])||!element(s.format,base+(i/l.elements)*l.bytes,i%l.elements,w)){
                st[lane]=Status::nonfinite;break;
            }
            const float p=w*x[i];sum[lane]+=p;
            if(!finite(p)||!finite(sum[lane])){st[lane]=Status::nonfinite;break;}
        }
        for(size_t stride=warp_lanes/2;stride;stride/=2)
            for(size_t lane=0;lane<stride;++lane)
                st[lane]=combine(st[lane],st[lane+stride],sum[lane],sum[lane+stride]);
        statuses[o]=st[0];output[o]=st[0]==Status::ok?sum[0]:0;
    }
    return Status::ok;
}
}
