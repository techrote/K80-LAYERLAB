// Header-free NVRTC bounded batch Q8_0 x Q8_0 for GK210 only.
// weights[row][nb][34], activation[batch][nb][34], output[batch][row] FP32.
// Two or four independent columns consume each row weight once per CTA warp.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 370
#error "Q8xQ8 grouped kernel is a compute_37 candidate only"
#endif
__device__ __forceinline__ int s8(unsigned v){v&=255u;return v<128u?(int)v:(int)v-256;}
__device__ __forceinline__ float h16(unsigned b){
 unsigned e=(b>>10)&31u,m=b&1023u,sign=(b&32768u)<<16;
 if(e==31u)return __uint_as_float(sign|0x7f800000u|(m<<13));
 if(e==0u){float v=ldexpf((float)m,-24);return sign?-v:v;}
 return __uint_as_float(sign|((e+112u)<<23)|(m<<13));
}
__device__ __forceinline__ bool finite32(float v){return (__float_as_uint(v)&0x7f800000u)!=0x7f800000u;}
template<unsigned B> __device__ void batch_dot(const unsigned short* w,const unsigned short* x,float* out,unsigned nb,unsigned rows){
 if(blockDim.x!=128||blockDim.y!=1||blockDim.z!=1||nb==0||nb>256||rows==0||rows>262144)return;
 extern __shared__ unsigned int sm[];
 unsigned halfwords=17u*nb, pad=(halfwords+1u)&~1u;
 unsigned short* sx=(unsigned short*)sm;
 float* scales=(float*)(sx+B*pad);
 for(unsigned i=threadIdx.x;i<B*halfwords;i+=128u){unsigned t=i/halfwords,k=i%halfwords;sx[t*pad+k]=x[i];}
 for(unsigned i=threadIdx.x;i<B*nb;i+=128u){unsigned t=i/nb,b=i%nb;scales[i]=h16(x[t*halfwords+b*17u]);}
 __syncthreads();
 unsigned lane=threadIdx.x&31u, row=blockIdx.x*4u+(threadIdx.x>>5u);
 if(row>=rows)return;
 unsigned group=lane>>2u,sub=lane&3u;
 const unsigned short* wr=w+(unsigned long long)row*halfwords;
 float sums[B]={};unsigned bad[B]={};
 for(unsigned base=0;base<nb;base+=8u){
  unsigned b=base+group; int dots[B]={};
  if(b<nb){
   const unsigned short* p=wr+b*17u+1u+sub*4u;
#pragma unroll
   for(unsigned k=0;k<4u;k++){
    unsigned wp=p[k]; int lo=s8(wp),hi=s8(wp>>8);
#pragma unroll
    for(unsigned t=0;t<B;t++){
     unsigned xp=sx[t*pad+b*17u+1u+sub*4u+k];
     dots[t]+=lo*s8(xp)+hi*s8(xp>>8);
    }
   }
  }
#pragma unroll
  for(unsigned t=0;t<B;t++){
   dots[t]+=__shfl_xor(dots[t],2,4);
   dots[t]+=__shfl_xor(dots[t],1,4);
   if(sub==0u&&b<nb){
    float wd=h16(wr[b*17u]),xd=scales[t*nb+b];
    if(!finite32(wd)||!finite32(xd))bad[t]=1u;
    else sums[t]+=(float)dots[t]*(wd*xd);
   }
  }
 }
#pragma unroll
 for(unsigned t=0;t<B;t++){
  for(unsigned s=16u;s;s>>=1u){float q=__shfl_down(sums[t],s);unsigned e=__shfl_down(bad[t],s);if(lane<s){sums[t]+=q;bad[t]|=e;}}
  if(lane==0u)out[(unsigned long long)t*rows+row]=(bad[t]||!finite32(sums[t]))?__uint_as_float(0x7fc00000u):sums[t];
 }
}
extern "C" __global__ void q8q8_batch2_warp4(const unsigned short*w,const unsigned short*x,float*out,unsigned nb,unsigned rows){batch_dot<2>(w,x,out,nb,rows);}
extern "C" __global__ void q8q8_batch4_warp4(const unsigned short*w,const unsigned short*x,float*out,unsigned nb,unsigned rows){batch_dot<4>(w,x,out,nb,rows);}

