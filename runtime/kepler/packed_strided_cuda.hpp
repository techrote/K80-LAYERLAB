#pragma once
#include "packed_strided.hpp"
#include <cuda_runtime_api.h>
namespace layerlab::kepler {
// Resident buffers remain caller-owned; launch can repeat over the same packed
// bank and dynamic activation/routing views. Current device, valid allocation
// spans, non-overlap and stream completion are caller responsibilities.
// No allocations, host copies, device changes or implicit sync.
cudaError_t launch_strided(StridedShape s,Extents e,const uint8_t* weights,
    const float* input,const uint32_t* slots,float* output,Status* statuses,
    cudaStream_t stream);
}
