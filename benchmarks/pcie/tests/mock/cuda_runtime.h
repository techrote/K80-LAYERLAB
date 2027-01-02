// Compile/refusal test only. Every GPU API aborts. Never use for physical qualification.
#pragma once
#include <cstdlib>
#include <cstddef>
using cudaError_t = int;
constexpr cudaError_t cudaSuccess=0, cudaErrorPeerAccessAlreadyEnabled=1;
constexpr unsigned cudaHostAllocDefault=0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
inline const char* cudaGetErrorString(cudaError_t){ std::abort(); }
inline cudaError_t cudaDeviceGetPCIBusId(char*,int,int){ std::abort(); }
inline cudaError_t cudaSetDevice(int){std::abort();}
inline cudaError_t cudaMemGetInfo(std::size_t*,std::size_t*){std::abort();}
inline cudaError_t cudaMalloc(void**,std::size_t){std::abort();}
inline cudaError_t cudaFree(void*){std::abort();}
inline cudaError_t cudaHostAlloc(void**,std::size_t,unsigned){std::abort();}
inline cudaError_t cudaFreeHost(void*){std::abort();}
inline cudaError_t cudaDeviceCanAccessPeer(int*,int,int){std::abort();}
inline cudaError_t cudaDeviceEnablePeerAccess(int,unsigned){std::abort();}
inline cudaError_t cudaGetLastError(){std::abort();}
inline cudaError_t cudaDeviceDisablePeerAccess(int){std::abort();}
inline cudaError_t cudaMemcpy(void*,const void*,std::size_t,cudaMemcpyKind){std::abort();}
inline cudaError_t cudaMemset(void*,int,std::size_t){std::abort();}
inline cudaError_t cudaDeviceSynchronize(){std::abort();}
inline cudaError_t cudaMemcpyPeer(void*,int,const void*,int,std::size_t){std::abort();}
