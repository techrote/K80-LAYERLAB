#pragma once
#include "packed.hpp"
#include <cuda_runtime_api.h>

namespace layerlab::kepler {
// Device pointers are caller-owned non-overlapping extents on the current
// device. No copy, allocation, synchronization or fallback is hidden here.
// Return indicates launch/shape only, not computation or numeric validity.
// Caller must complete the stream and inspect each device Status before use.
cudaError_t launch_packed(Shape s,Extents e,const uint8_t* device_weights,
                          const float* device_input,const uint32_t* device_slots,
                          float* device_output,Status* device_status,cudaStream_t stream);
}
