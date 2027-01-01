#include <cuda_runtime.h>
#include "packed_cuda.hpp"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 370
#error "LayerLab Kepler reference requires native sm_37 code generation"
#endif

namespace layerlab::kepler {
namespace {
__global__ void packed_kernel(Shape s,Sizes n,const uint8_t* weights,
                              const float* input,const uint32_t* slots,
                              float* output,Status* statuses) {
    const size_t out=blockIdx.x;
    const size_t route=out/s.rows, row=out%s.rows, t=threadIdx.x;
    const uint32_t slot=slots[route];
    // Entire block follows same slot branch, so no divergent barrier.
    if(slot>=s.slots) {
        if(t==0) { output[out]=0; statuses[out]=Status::invalid_slot; }
        return;
    }
    __shared__ float sums[lanes];
    __shared__ Status status[lanes];
    const uint8_t* base=weights+size_t(slot)*n.slot_bytes+row*n.row_bytes;
    const float* x=input+(s.route_inputs?route*s.cols:0);
    status[t]=partial(s.format,base,x,s.cols,t,sums[t]);
    __syncthreads();
    for(size_t stride=lanes/2;stride;stride/=2) {
        if(t<stride) status[t]=combine(status[t],status[t+stride],sums[t],sums[t+stride]);
        __syncthreads();
    }
    if(t==0) {
        statuses[out]=status[0];
        output[out]=status[0]==Status::ok?sums[0]:0;
    }
}
}

cudaError_t launch_packed(Shape s,Extents e,const uint8_t* weights,
                          const float* input,const uint32_t* slots,float* output,
                          Status* statuses,cudaStream_t stream) {
    Sizes n{};
    if(!exact_extents(s,e,n)||!weights||!input||!slots||!output||!statuses)
        return cudaErrorInvalidValue;
    const auto prior=cudaPeekAtLastError();
    if(prior!=cudaSuccess) return prior; // do not conceal a prior failed launch
    packed_kernel<<<static_cast<unsigned>(n.output_elements),lanes,0,stream>>>(
        s,n,weights,input,slots,output,statuses);
    return cudaPeekAtLastError();
}
}
