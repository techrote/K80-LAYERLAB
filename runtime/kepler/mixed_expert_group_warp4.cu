// K80-LAYERLAB compile-only grouped selected expert operator, SM37 only.
// Exact Qwen4 GGUF codes, FP32 activations. No device/runtime API or router.
#ifdef LAYERLAB_MIXED_HOST_TEST
#include <cmath>
#define LAB_D inline
static constexpr int iq_values[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 370
#error "mixed selected expert kernel is a compute_37 candidate only"
#endif
#define LAB_D __device__ __forceinline__
__device__ __constant__ int iq_values[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
#endif
LAB_D bool finite32(float v){return v<=3.402823466e38F&&v>=-3.402823466e38F;}
LAB_D unsigned block_elems(unsigned q){return q==8u?32u:(q==12u||q==13u||q==14u||q==23u)?256u:0u;}
LAB_D unsigned block_bytes(unsigned q){return q==8u?34u:q==12u?144u:q==13u?176u:q==14u?210u:q==23u?136u:0u;}
LAB_D bool actual_triplet(unsigned g,unsigned u,unsigned d){
 return g==u&&((g==12u&&(d==13u||d==14u))||(g==23u&&d==13u)||(g==13u&&d==14u)||(g==14u&&d==8u));
}
LAB_D unsigned read16(const unsigned char* p){return unsigned(p[0])|(unsigned(p[1])<<8);}
LAB_D int sbyte(unsigned b){return b<128u?int(b):int(b)-256;}
LAB_D bool half16(const unsigned char* p,float& v){
 unsigned b=read16(p),e=(b>>10)&31u,m=b&1023u;
 if(e==31u)return false;
 float a=e?ldexpf(float(1024u+m),int(e)-25):ldexpf(float(m),-24);
 v=(b&32768u)?-a:a;return true;
}
LAB_D bool weight_element(unsigned type,const unsigned char* b,unsigned i,float& v){
 float d=0,m=0;
 if(type==8u){if(i>=32u||!half16(b,d))return false;v=d*float(sbyte(b[2u+i]));}
 else if(type==12u||type==13u){
  if(i>=256u||!half16(b,d)||!half16(b+2,m))return false;
  unsigned g=i/32u,k=i%32u;const unsigned char* s=b+4;
  unsigned sc=g<4u?s[g]&63u:(s[g+4u]&15u)|((s[g-4u]>>6)<<4);
  unsigned mn=g<4u?s[g+4u]&63u:(s[g+4u]>>4)|((s[g]>>6)<<4);
  unsigned lo=type==13u?48u:16u;
  unsigned n=(b[lo+32u*(g/2u)+k]>>(4u*(g%2u)))&15u;
  if(type==13u)n+=16u*((b[16u+k]>>g)&1u);
  v=(d*float(sc))*float(n)-m*float(mn);
 }else if(type==14u){
  if(i>=256u||!half16(b+208,d))return false;
  unsigned h=i/128u,j=i%128u,g=j/32u,k=j%32u;
  int lo=(b[64u*h+32u*(g%2u)+k]>>(4u*(g/2u)))&15u;
  int hi=(b[128u+32u*h+k]>>(2u*g))&3u;
  v=(d*float(sbyte(b[192u+i/16u])))*float(lo+16*hi-32);
 }else if(type==23u){
  // IQ4_XS: d16, scales_h16, scales_l[4], nonlinear nibble table[128].
  if(i>=256u||!half16(b,d))return false;
  unsigned g=i/32u,k=i%32u;
  unsigned low=(b[4u+g/2u]>>(4u*(g%2u)))&15u;
  unsigned high=(read16(b+2u)>>(2u*g))&3u;
  int scale=int(low|high<<4)-32;
  unsigned code=(b[8u+16u*g+k%16u]>>(k>=16u?4u:0u))&15u;
  v=(d*float(scale))*float(iq_values[code]);
 }else return false;
 return finite32(v);
}
LAB_D bool row_partial(unsigned q,const unsigned char* row,const float* x,unsigned width,unsigned lane,float& out){
 unsigned elems=block_elems(q),bytes=block_bytes(q);out=0.f;
 if(!elems||width%elems||lane>=32u)return false;
 for(unsigned i=lane;i<width;i+=32u){
  float w=0.f;
  if(!finite32(x[i])||!weight_element(q,row+(i/elems)*bytes,i%elems,w))return false;
  float term=w*x[i];if(!finite32(term))return false;
  out+=term;if(!finite32(out))return false;
 }
 return true;
}
LAB_D bool gated(float gate,float up,float& z){
 if(!finite32(gate)||!finite32(up))return false;
 float a=gate>=0.f?gate/(1.f+expf(-gate)):(gate*expf(gate))/(1.f+expf(gate));
 z=a*up;return finite32(z);
}
#ifndef LAYERLAB_MIXED_HOST_TEST
LAB_D void reduce(float& a,unsigned& bad){
 unsigned lane=threadIdx.x&31u;
 for(unsigned k=16u;k;k>>=1u){
  float peer=__shfl_down(a,k);unsigned pb=__shfl_down(bad,k);
  if(lane<k){a+=peer;bad|=pb;if(!finite32(a))bad=1u;}
 }
}
LAB_D bool full_shape(unsigned x,unsigned count,unsigned routes,unsigned g,unsigned u,unsigned d){
 return actual_triplet(g,u,d)&&count&&count<=256u&&routes&&routes<=8u&&routes<=count&&blockDim.x==128u&&blockDim.y==1u&&blockDim.z==1u&&gridDim.x==x&&gridDim.y==routes&&gridDim.z==1u;
}
// Caller must validate exact nonoverlapping buffer extents and common local slot map.
// Status 0=OK, 1=invalid local slot, 2=nonfinite/projection failure. Preinitialize
// every status to nonzero before dispatch; descriptor refusal writes nothing.
// Fused gate/up bank [slot][512][2048 packed]; x[2048], scratch[route][512].
extern "C" __global__ void mixed_expert_gate_up(
 const unsigned char* gate,const unsigned char* up,const float* x,const unsigned* slots,
 float* scratch,unsigned* state,unsigned count,unsigned routes,unsigned g,unsigned u,unsigned d){
 if(!full_shape(128u,count,routes,g,u,d))return;
 unsigned route=blockIdx.y,row=blockIdx.x*4u+(threadIdx.x>>5u),lane=threadIdx.x&31u;
 unsigned slot=slots[route],index=route*512u+row;
 if(slot>=count){if(!lane){scratch[index]=0.f;state[index]=1u;}return;}
 __shared__ float input[2048];
 for(unsigned i=threadIdx.x;i<2048u;i+=128u)input[i]=x[i];
 __syncthreads();
 unsigned rb=(2048u/block_elems(g))*block_bytes(g),ub=(2048u/block_elems(u))*block_bytes(u);
 unsigned long long ri=(unsigned long long)slot*512u+row;
 float a=0.f,b=0.f,z=0.f;unsigned badA=!row_partial(g,gate+ri*rb,input,2048u,lane,a),badB=!row_partial(u,up+ri*ub,input,2048u,lane,b);
 reduce(a,badA);reduce(b,badB);
 if(!lane){unsigned bad=badA|badB;if(!bad&&!gated(a,b,z))bad=1u;scratch[index]=bad?0.f:z;state[index]=bad?2u:0u;}
}
// Grouped down bank [slot][2048][512 packed], intermediate on the same device.
// Output is unweighted, ordered route-major; upstream failure invalidates entire route.
extern "C" __global__ void mixed_expert_down(
 const unsigned char* down,const float* scratch,const unsigned* upstream,const unsigned* slots,
 float* output,unsigned* state,unsigned count,unsigned routes,unsigned g,unsigned u,unsigned d){
 if(!full_shape(512u,count,routes,g,u,d))return;
 unsigned route=blockIdx.y,row=blockIdx.x*4u+(threadIdx.x>>5u),lane=threadIdx.x&31u;
 unsigned slot=slots[route],index=route*2048u+row;
 if(slot>=count){if(!lane){output[index]=0.f;state[index]=1u;}return;}
 __shared__ float input[512];__shared__ unsigned failed;
 if(!threadIdx.x)failed=0u;__syncthreads();
 for(unsigned i=threadIdx.x;i<512u;i+=128u){
  unsigned ix=route*512u+i;float v=scratch[ix];input[i]=v;
  if(upstream[ix]||!finite32(v))atomicOr(&failed,1u);
 }
 __syncthreads();
 if(failed){if(!lane){output[index]=0.f;state[index]=2u;}return;}
 unsigned rb=(512u/block_elems(d))*block_bytes(d);
 unsigned long long ri=(unsigned long long)slot*2048u+row;
 float z=0.f;unsigned bad=!row_partial(d,down+ri*rb,input,512u,lane,z);
 reduce(z,bad);
 if(!lane){output[index]=bad?0.f:z;state[index]=bad?2u:0u;}
}
#endif
#undef LAB_D

