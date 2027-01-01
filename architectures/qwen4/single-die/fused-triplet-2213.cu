// Header-free NVRTC candidate, packed Q8_0 weights AND Q8_0 activation.
// SM3.7 only. 4 row-warps/CTA, 8 Q8 blocks per warp iteration.
// Launch: grid=(rows+3)/4, block=128, shared=q8q8_shared_bytes(nb).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 370
#error "Q8xQ8 grouped kernel is a compute_37 candidate only"
#endif
__device__ __forceinline__ int q8_signed(unsigned b) {
    b&=255u;return b<128u?(int)b:(int)b-256;
}
__device__ __forceinline__ float q8_half(unsigned b) {
    unsigned e=(b>>10)&31u,m=b&1023u;
    unsigned sign=(b&32768u)<<16;
    if(e==31u)return __uint_as_float(sign|0x7f800000u|(m<<13));
    if(e==0u){float v=ldexpf((float)m,-24);return sign?-v:v;}
    return __uint_as_float(sign|((e+112u)<<23)|(m<<13));
}
__device__ __forceinline__ bool q8_finite(float v) {
    return (__float_as_uint(v)&0x7f800000u)!=0x7f800000u;
}
extern "C" __global__ void q8q8_group4_warp4(
    const unsigned short *weights,const unsigned short *activation,float *out,
    unsigned nb,unsigned rows) {
    const unsigned slot=blockIdx.y;
    if(slot>=8u||nb!=16u||rows!=2048u)return;
    const int * ids=(const int*)(activation+8u*17u*nb);
    const int expert=ids[slot];
    if(expert<0||expert>=256)return;
    weights+=(unsigned long long)expert*rows*17u*nb;
    activation+=slot*17u*nb;
    out+=slot*rows;
    // Invalid launch is a caller error; do not access any buffer.
    // A host must validate exact extents and two-byte alignment before launch.
    if(blockDim.x!=128u||blockDim.y!=1u||blockDim.z!=1u||
       nb==0u||nb>256u||rows==0u||rows>262144u)return;
    extern __shared__ unsigned int shared_words[];
    unsigned short *sx=(unsigned short*)shared_words;
    // Round packed activation extent up to a four-byte boundary.
    unsigned halfwords=17u*nb;
    float *scales=(float*)(sx+((halfwords+1u)&~1u));
    // Reuse packed activation and scales across four output rows in a CTA.
    // All threads reach this barrier, even the final inactive row warp.
    for(unsigned i=threadIdx.x;i<halfwords;i+=128u)sx[i]=activation[i];
    for(unsigned b=threadIdx.x;b<nb;b+=128u)scales[b]=q8_half(activation[17u*b]);
    __syncthreads();
    unsigned warp=threadIdx.x>>5u,lane=threadIdx.x&31u;
    unsigned row=blockIdx.x*4u+warp;
    if(row>=rows)return; // warp-uniform after CTA barrier
    unsigned group=lane>>2u,sub=lane&3u;
    const unsigned short *w=weights+(unsigned long long)row*halfwords;
    float accum=0.0f;unsigned bad=0u;
    for(unsigned base=0;base<nb;base+=8u){
        unsigned b=base+group;
        int dot=0;
        if(b<nb){
            const unsigned short *p=w+b*17u+1u+sub*4u;
            const unsigned short *q=sx+b*17u+1u+sub*4u;
#pragma unroll
            for(unsigned k=0;k<4u;k++){
                unsigned wp=p[k],xp=q[k];
                dot+=q8_signed(wp)*q8_signed(xp)+q8_signed(wp>>8)*q8_signed(xp>>8);
            }
        }
        // Four-lane reduction, two shuffles per packed 32-value dot.
        // All lanes participate, including a non-divisible final block group.
        dot += __shfl_xor(dot,2,4);
        dot += __shfl_xor(dot,1,4);
        
        if(sub==0u&&b<nb){
            float wd=q8_half(w[b*17u]),xd=scales[b];
            if(!q8_finite(wd)||!q8_finite(xd))bad=1u;
            else accum+=(float)dot*(wd*xd);
        }
    }
    // Only group leaders contain sums; legacy shuffle reduction across row.
    for(unsigned s=16u;s;s>>=1u){
        float peer=__shfl_down(accum,s);
        unsigned peer_bad=__shfl_down(bad,s);
        if(lane<s){accum+=peer;bad|=peer_bad;}
    }
    // NaN is an explicit refusal sentinel, never a successful zero product.
    // #5 must reject it through the existing independent CPU oracle.
    if(lane==0u)out[row]=(bad||!q8_finite(accum))?__uint_as_float(0x7fc00000u):accum;
}


// Q6_K packed weights x actual Q8_K quantized activation, SM37 only.
// 4 row warps/CTA, 8 superblocks of 256 per 2048-element row.
extern "C" __global__ void q6q8_group4_warp4(const unsigned char *weights,const unsigned char *activation,float *out,unsigned nb,unsigned rows,int xrows) {
    unsigned slot=blockIdx.y,warp=threadIdx.x>>5,lane=threadIdx.x&31u;
    if(slot>=8u||nb!=8u||rows!=512u||(xrows!=1&&xrows!=8)||blockDim.x!=128u||blockDim.y!=1u||blockDim.z!=1u)return;
    const int * ids=(const int*)(activation+(unsigned)xrows*2336u);
    int expert=ids[slot]; if(expert<0||expert>=256)return;
    weights+=(unsigned long long)expert*860160u;
    activation+=(xrows==1?0u:slot)*2336u;out+=slot*512u;
    extern __shared__ unsigned int shared_words[];
    unsigned char *sx=(unsigned char*)shared_words;
    for(unsigned k=threadIdx.x;k<584u;k+=128u)shared_words[k]=((const unsigned int*)activation)[k];
    __syncthreads();
    unsigned row=blockIdx.x*4u+warp;
    if(row>=512u)return;
    const unsigned char *w=weights+(unsigned long long)row*1680u;
    float accum=0.0f; unsigned bad=0;
    for(unsigned b=0;b<8;b++){
        const unsigned char *p=w+b*210u,*x=sx+b*292u;
        int dot=0;
#pragma unroll
        for(unsigned group=0;group<8;group++){
            unsigned q=lane+32u*group,half=q/128u,part=(q%128u)/32u;
            unsigned lo=(p[half*64u+(part&1u)*32u+lane]>>(part>=2u?4u:0u))&15u;
            unsigned hi=(p[128u+half*32u+lane]>>(part*2u))&3u;
            int v=(int)(lo|(hi<<4u))-32;
            dot += v*q8_signed(x[4u+q])*q8_signed(p[192u+q/16u]);
        }
        for(unsigned s=16;s;s>>=1)dot+=__shfl_down(dot,s);
        if(lane==0u){
            float wd=q8_half((unsigned)p[208]|((unsigned)p[209]<<8)),xd=*(const float*)x;
            if(!q8_finite(wd)||!q8_finite(xd))bad=1;
            else accum+=(float)dot*(wd*xd);
        }
    }
    if(lane==0u)out[row]=(bad||!q8_finite(accum))?__uint_as_float(0x7fc00000u):accum;
}

// Resident synthetic top-eight fixture, based on the #7 combined gate/up
// concept and the exact #5 packed-dot kernels above. No router or GGML graph
// integration; the host must retain every selected byte check and CPU oracle.
__device__ __forceinline__ float bf16_rne(float x) {
    unsigned u=__float_as_uint(x);
    if(!q8_finite(x))return __uint_as_float(0x7fc00000u);
    return __uint_as_float((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}
__device__ __forceinline__ float q6_row(const unsigned char *w,const unsigned char *sx,unsigned lane){
    float sum=0.f;unsigned bad=0;
    for(unsigned b=0;b<8u;b++){
        const unsigned char *p=w+b*210u,*x=sx+b*292u;int dot=0;
        for(unsigned group=0;group<8u;group++){
            unsigned q=lane+32u*group,half=q/128u,part=(q%128u)/32u;
            unsigned lo=(p[half*64u+(part&1u)*32u+lane]>>(part>=2u?4u:0u))&15u;
            unsigned hi=(p[128u+half*32u+lane]>>(part*2u))&3u;
            dot+=((int)(lo|(hi<<4u))-32)*q8_signed(x[4u+q])*q8_signed(p[192u+q/16u]);
        }
        for(unsigned shift=16u;shift;shift>>=1u)dot+=__shfl_down(dot,shift);
        if(lane==0u){
            float wd=q8_half((unsigned)p[208]|((unsigned)p[209]<<8)),xd=*(const float*)x;
            if(!q8_finite(wd)||!q8_finite(xd))bad=1u;else sum+=(float)dot*(wd*xd);
        }
    }
    return (bad||!q8_finite(sum))?__uint_as_float(0x7fc00000u):sum;
}
extern "C" __global__ void q6q8_pair_resident(const unsigned char *gate,const unsigned char *up,const unsigned char *activation,float *g,float *u,unsigned banks){
    if(blockDim.x!=128u||blockDim.y!=1u||blockDim.z!=1u||blockIdx.y>=8u||blockIdx.x>=128u||banks!=8u)return;
    const unsigned slot=blockIdx.y,lane=threadIdx.x&31u,row=blockIdx.x*4u+(threadIdx.x>>5);
    const int expert=((const int*)(activation+2336u))[slot];if(expert<0||expert>=(int)banks)return;
    extern __shared__ unsigned int sxw[];
    for(unsigned i=threadIdx.x;i<584u;i+=128u)sxw[i]=((const unsigned int*)activation)[i];
    __syncthreads();
    const unsigned long long offset=(unsigned long long)expert*860160u+(unsigned long long)row*1680u;
    const float a=q6_row(gate+offset,(const unsigned char*)sxw,lane);
    const float b=q6_row(up+offset,(const unsigned char*)sxw,lane);
    if(lane==0u){g[slot*512u+row]=a;u[slot*512u+row]=b;}
}
// One warp packs each 32-wide real Q8_0 block. AVX2 CPU convention uses
// d=amax/127, reciprocal=127/amax and ties-to-even. Explicit BF16 stage
// boundaries; modes model the two known matmul destination types separately.
extern "C" __global__ void swiglu_pack_resident(const float *g,const float *u,const unsigned char *activation,unsigned char *packed,float *act,int crop_inputs){
    if(blockDim.x!=128u||blockDim.y!=1u||blockDim.z!=1u||blockIdx.x>=32u||blockIdx.y!=0u)return;
    unsigned block=blockIdx.x*4u+(threadIdx.x>>5),lane=threadIdx.x&31u,i=block*32u+lane;
    float a=g[i],b=u[i];if(crop_inputs){a=bf16_rne(a);b=bf16_rne(b);}
    float v=bf16_rne((a/(1.f+expf(-a)))*b);
    act[i]=v;
    unsigned bad=!q8_finite(v);
    float amax=bad?0.f:fabsf(v);
    for(unsigned s=16u;s;s>>=1u){amax=fmaxf(amax,__shfl_xor(amax,s));bad|=__shfl_xor(bad,s);}
    unsigned char *p=packed+block*34u;
    float d=amax/127.f,id=amax?127.f/amax:0.f;
    if(lane==0u){unsigned short half;asm("cvt.rn.f16.f32 %0, %1;" : "=h"(half) : "f"(d));if(bad)half=0x7e00u;p[0]=half&255u;p[1]=half>>8u;}
    p[2u+lane]=(unsigned char)(bad?0:__float2int_rn(v*id));
    if(blockIdx.x==0u&&threadIdx.x<32u)packed[4352u+threadIdx.x]=activation[2336u+threadIdx.x];
}
extern "C" __global__ void weighted_join_resident(const float *down,const float *weights,float *out,int crop_down){
    unsigned i=blockIdx.x*128u+threadIdx.x;
    if(blockDim.x!=128u||blockDim.y!=1u||blockDim.z!=1u||blockIdx.y!=0u||i>=2048u)return;
    float sum=0.f;
    for(unsigned e=0;e<8u;e++){
        float d=down[e*2048u+i];if(crop_down)d=bf16_rne(d);
        float w=weights[e];
        float weighted=bf16_rne(d*w);
        sum=e?bf16_rne(sum+weighted):weighted;
    }
    out[i]=sum;
}
