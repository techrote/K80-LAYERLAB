#include <cuda_runtime.h>
#include "packed_strided_cuda.hpp"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 370
#error "Strided warp path is qualified for SM3.7 code generation only"
#endif
namespace layerlab::kepler {
namespace {
__global__ void strided_kernel(StridedShape s,StridedSizes n,const uint8_t* weights,
    const float* input,const uint32_t* slots,float* output,Status* statuses) {
    const unsigned lane=threadIdx.x%warp_lanes;
    const size_t o=size_t(blockIdx.x)*row_warps+threadIdx.x/warp_lanes;
    if(o>=n.outputs)return; // warp-uniform; never a partial warp
    const size_t r=o/s.rows,row=o%s.rows;
    const uint32_t slot=slots[r];
    if(slot>=s.slots){
        if(lane==0){output[o]=0;statuses[o]=Status::invalid_slot;}
        return;
    }
    const auto* base=weights+size_t(slot)*s.slot_stride_bytes+row*s.row_stride_bytes;
    const auto* x=input+(s.route_inputs?r*s.input_stride_elements:0);
    float sum=0;
    unsigned bad=0;
    // Uniform iterations across all 32 lanes, including logical tail lanes.
    const auto l=layout(s.format);
    const size_t steps=s.cols/warp_lanes+(s.cols%warp_lanes!=0);
    for(size_t step=0;step<steps;++step){
        const size_t i=step*warp_lanes+lane;
        float w=0;
        unsigned ok=1;
        if(s.format==Format::q8_0){
            const auto* block=base+step*34;
            // One scale decode per warp per block, rather than 32 decodes.
            float scale=0;
            if(lane==0)ok=half(block,scale)?1U:0U;
            scale=__shfl(scale,0);
            ok=__shfl(ok,0);
            if(i<s.cols)w=scale*signed_byte(block[2+lane]);
        }else if(i<s.cols){
            ok=element(s.format,base+(i/l.elements)*l.bytes,i%l.elements,w)?1U:0U;
        }
        if(i<s.cols){
            if(!ok||!finite(x[i])||!finite(w))bad=1;
            else if(!bad){
                const float p=w*x[i];sum+=p;
                if(!finite(p)||!finite(sum))bad=1;
            }
        }
    }
    // Legacy warp shuffle is native on Kepler. All active lanes execute each
    // shuffle, and only lanes below stride consume the peer value.
    for(unsigned stride=16;stride;stride/=2){
        const float rhs=__shfl_down(sum,stride);
        const unsigned peer_bad=__shfl_down(bad,stride);
        if(lane<stride){
            bad|=peer_bad;
            if(!bad){sum+=rhs;if(!finite(sum))bad=1;}
        }
    }
    if(lane==0){output[o]=bad?0:sum;statuses[o]=bad?Status::nonfinite:Status::ok;}
}
}
cudaError_t launch_strided(StridedShape s,Extents e,const uint8_t* weights,
    const float* input,const uint32_t* slots,float* output,Status* statuses,
    cudaStream_t stream){
    StridedSizes n{};
    if(!strided_extents(s,e,n)||!weights||!input||!slots||!output||!statuses)
        return cudaErrorInvalidValue;
    const auto prior=cudaPeekAtLastError();if(prior!=cudaSuccess)return prior;
    const unsigned blocks=static_cast<unsigned>((n.outputs+row_warps-1)/row_warps);
    strided_kernel<<<blocks,warp_lanes*row_warps,0,stream>>>(
        s,n,weights,input,slots,output,statuses);
    return cudaPeekAtLastError();
}
}
