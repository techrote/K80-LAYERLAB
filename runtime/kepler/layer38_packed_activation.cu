// Layer38 observed Q6_K/Q6_K/Q8_0, authoritative CPU-produced Q8 activations.
// Compile-only: no dispatch, packing approximation, model custody or GPU admission.
#ifdef LAYERLAB_PACKED_ACT_HOST
#include <cmath>
#include <cstring>
#define ACT_D inline
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 370
#error "packed activation kernel is a compute_37 candidate only"
#endif
#define ACT_D __device__ __forceinline__
#endif
namespace layer38 {
constexpr unsigned gwidth=2048,grows=512,dwidth=512,drows=2048,q6bytes=210,q8kbytes=292,q8bytes=34;
ACT_D bool finite(float x){return x>=-3.402823466e38F&&x<=3.402823466e38F;}
ACT_D unsigned u16(const unsigned char* p){return unsigned(p[0])|(unsigned(p[1])<<8);}
ACT_D int s8(unsigned x){return x<128?int(x):int(x)-256;}
ACT_D int s16(unsigned x){return x<32768?int(x):int(x)-65536;}
ACT_D float f32(const unsigned char* p){unsigned v=unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
#ifdef LAYERLAB_PACKED_ACT_HOST
 float f;std::memcpy(&f,&v,4);return f;
#else
 return __uint_as_float(v);
#endif
}
ACT_D bool half(const unsigned char* p,float& x){unsigned b=u16(p),e=(b>>10)&31,m=b&1023;if(e==31)return false;float a=e?ldexpf(float(1024+m),int(e)-25):ldexpf(float(m),-24);x=b&32768?-a:a;return true;}
ACT_D int q6_integer(const unsigned char* b,unsigned i){unsigned h=i/128,j=i%128,g=j/32,k=j%32;int lo=(b[64*h+32*(g%2)+k]>>(4*(g/2)))&15,hi=(b[128+32*h+k]>>(2*g))&3;return s8(b[192+i/16])*(lo+16*hi-32);}
ACT_D bool validate_q8k(const unsigned char* b){float d=f32(b);if(!finite(d))return false;for(unsigned g=0;g<16;++g){int sum=0;for(unsigned k=0;k<16;++k){int v=s8(b[4+16*g+k]);if(v==-128||(d==0.f&&v!=0))return false;sum+=v;}
 // Native zero block initializes d/qs but deliberately leaves bsums untouched.
 if(d!=0.f&&sum!=s16(u16(b+260+2*g)))return false;}return true;}
ACT_D bool validate_q8(const unsigned char* b){float d;if(!half(b,d)||d<0.f)return false;for(unsigned i=0;i<32;++i)if(s8(b[2+i])==-128)return false;return true;}
ACT_D int partial6(const unsigned char* w,const unsigned char* x,unsigned lane){int sum=0;for(unsigned i=lane;i<256;i+=32)sum+=q6_integer(w,i)*s8(x[4+i]);return sum;}
ACT_D int partial8(const unsigned char* w,const unsigned char* x,unsigned lane){return s8(w[2+lane])*s8(x[2+lane]);}
ACT_D bool scale6(const unsigned char* w,const unsigned char* x,float& d){float a;if(!half(w+208,a))return false;d=a*f32(x);return finite(d);}
ACT_D bool scale8(const unsigned char* w,const unsigned char* x,float& d){float a,b;if(!half(w,a)||!half(x,b))return false;d=a*b;return finite(d);}
ACT_D bool gate(float a,float b,float& z){if(!finite(a)||!finite(b))return false;float s=a>=0.f?a/(1.f+expf(-a)):(a*expf(a))/(1.f+expf(a));z=s*b;return finite(z);}
#ifdef LAYERLAB_PACKED_ACT_HOST
// Literal integer warp block reduction order is exact; FP32 FMA across blocks
// is not promised bit-identical to AVX2's eight accumulation lanes.
ACT_D bool row6(const unsigned char* w,const unsigned char* x,unsigned width,float& out){out=0;if(!width||width%256)return false;for(unsigned b=0;b<width/256;++b){const auto* wb=w+b*q6bytes;const auto* xb=x+b*q8kbytes;float d;int total=0;if(!validate_q8k(xb)||!scale6(wb,xb,d))return false;for(unsigned l=0;l<32;++l)total+=partial6(wb,xb,l);out=fmaf(d,float(total),out);if(!finite(out))return false;}return true;}
ACT_D bool row8(const unsigned char* w,const unsigned char* x,unsigned width,float& out){out=0;if(!width||width%32)return false;for(unsigned b=0;b<width/32;++b){const auto* wb=w+b*q8bytes;const auto* xb=x+b*q8bytes;float d;int total=0;if(!validate_q8(xb)||!scale8(wb,xb,d))return false;for(unsigned l=0;l<32;++l)total+=partial8(wb,xb,l);out=fmaf(d,float(total),out);if(!finite(out))return false;}return true;}
#else
ACT_D int warp_sum(int x){unsigned l=threadIdx.x&31;for(unsigned d=16;d;d>>=1){int y=__shfl_down(x,d);if(l<d)x+=y;}return x;}
ACT_D bool shape(unsigned banks,unsigned routes,unsigned gx){return banks&&banks<=256&&routes==8&&routes<=banks&&blockDim.x==128&&blockDim.y==1&&blockDim.z==1&&gridDim.x==gx&&gridDim.y==routes&&gridDim.z==1;}
// Status must be preinitialised nonzero; every launch extent/ordered slot map
// checked by independent host owner. No automatic conversion or fallback.
extern "C" __global__ void layer38_q8k_gate_up(const unsigned char* gate_bank,const unsigned char* up_bank,const unsigned char* packed_x,const unsigned* slots,float* scratch,unsigned* status,unsigned banks,unsigned routes){
 if(!shape(banks,routes,128))return;
 unsigned route=blockIdx.y,row=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31,ix=route*grows+row,slot=slots[route];
 if(slot>=banks){if(!lane){scratch[ix]=0;status[ix]=1;}return;}
 __shared__ unsigned char input[8*q8kbytes];__shared__ unsigned failed;
 if(!threadIdx.x)failed=0;for(unsigned i=threadIdx.x;i<sizeof(input);i+=128)input[i]=packed_x[i];__syncthreads();
 if(threadIdx.x<8&&!validate_q8k(input+threadIdx.x*q8kbytes))atomicOr(&failed,1u);__syncthreads();
 if(failed){if(!lane){scratch[ix]=0;status[ix]=2;}return;}
 const unsigned long long off=(static_cast<unsigned long long>(slot)*grows+row)*8*q6bytes;float a=0,b=0;unsigned bad=0;
 for(unsigned k=0;k<8;++k){const auto* x=input+k*q8kbytes;const auto* g=gate_bank+off+k*q6bytes;const auto* u=up_bank+off+k*q6bytes;int ga=warp_sum(partial6(g,x,lane)),ub=warp_sum(partial6(u,x,lane));if(!lane){float dg,du;if(!scale6(g,x,dg)||!scale6(u,x,du)){bad=1;}else{a=fmaf(dg,float(ga),a);b=fmaf(du,float(ub),b);if(!finite(a)||!finite(b))bad=1;}}}
 if(!lane){float z=0;if(!bad&&!gate(a,b,z))bad=1;scratch[ix]=bad?0:z;status[ix]=bad?2:0;}
}
// Down pack is a separate authoritative CPU conversion of each route's 512
// F32 scratch values. No GPU packer or round-trip timing is implied.
extern "C" __global__ void layer38_q8_down(const unsigned char* down_bank,const unsigned char* packed_routes,const unsigned* upstream_status,const unsigned* slots,float* output,unsigned* status,unsigned banks,unsigned routes){
 if(!shape(banks,routes,512))return;
 unsigned route=blockIdx.y,row=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31,ix=route*drows+row,slot=slots[route];
 if(slot>=banks){if(!lane){output[ix]=0;status[ix]=1;}return;}
 __shared__ unsigned char input[16*q8bytes];__shared__ unsigned failed;
 if(!threadIdx.x)failed=0;for(unsigned i=threadIdx.x;i<sizeof(input);i+=128)input[i]=packed_routes[route*sizeof(input)+i];__syncthreads();
 for(unsigned i=threadIdx.x;i<grows;i+=128)if(upstream_status[route*grows+i])atomicOr(&failed,1u);
 __syncthreads();if(threadIdx.x<16&&!validate_q8(input+threadIdx.x*q8bytes))atomicOr(&failed,1u);__syncthreads();
 if(failed){if(!lane){output[ix]=0;status[ix]=2;}return;}
 const unsigned long long off=(static_cast<unsigned long long>(slot)*drows+row)*16*q8bytes;float z=0;unsigned bad=0;
 for(unsigned k=0;k<16;++k){const auto* x=input+k*q8bytes;const auto* w=down_bank+off+k*q8bytes;int total=warp_sum(partial8(w,x,lane));if(!lane){float d;if(!scale8(w,x,d))bad=1;else{z=fmaf(d,float(total),z);if(!finite(z))bad=1;}}}
 if(!lane){output[ix]=bad?0:z;status[ix]=bad?2:0;}
}
#endif
} // namespace layer38
#undef ACT_D
