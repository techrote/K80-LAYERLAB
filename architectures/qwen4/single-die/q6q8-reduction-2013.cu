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
    const int *ids=(const int*)(activation+(unsigned)xrows*2336u);
    int expert=ids[slot]; if(expert<0||expert>=256)return;
    weights+=(unsigned long long)expert*860160u;
    activation+=(xrows==1?0u:slot)*2336u;out+=slot*512u;
    extern __shared__ unsigned int shared_words[];
    unsigned char *sx=(unsigned char*)shared_words;
    for(unsigned k=threadIdx.x;k<584u;k+=128u)shared_words[k]=((const unsigned int*)activation)[k];
    __syncthreads();
    unsigned row=blockIdx.x*4u+warp;
    if(row>=512u)return;
    // Eight four-lane groups each reduce one complete 256-value Q6_K/Q8_K block.
    // Integer dot is exact. Preserve preceding serial scale/add order in lane zero.
    unsigned b=lane>>2u,sub=lane&3u;
    const unsigned char *p=weights+(unsigned long long)row*1680u+b*210u,*x=sx+b*292u;
    int dot=0;
#pragma unroll
    for(unsigned group=0;group<8;group++){
#pragma unroll
        for(unsigned i=0;i<8;i++){
            unsigned k=sub*8u+i,q=k+32u*group,half=q/128u,part=(q%128u)/32u;
            unsigned lo=(p[half*64u+(part&1u)*32u+k]>>(part>=2u?4u:0u))&15u;
            unsigned hi=(p[128u+half*32u+k]>>(part*2u))&3u;
            dot+=((int)(lo|(hi<<4u))-32)*q8_signed(x[4u+q])*q8_signed(p[192u+q/16u]);
        }
    }
    dot+=__shfl_xor(dot,2,4);dot+=__shfl_xor(dot,1,4);
    float wd=q8_half((unsigned)p[208]|((unsigned)p[209]<<8)),xd=*(const float*)x;
    float v=(!q8_finite(wd)||!q8_finite(xd))?__uint_as_float(0x7fc00000u):(float)dot*(wd*xd);
    float accum=0.0f;
#pragma unroll
    for(unsigned i=0;i<8;i++){float peer=__shfl(v,i*4u);if(lane==0u)accum+=peer;}
    if(lane==0u)out[row]=q8_finite(accum)?accum:__uint_as_float(0x7fc00000u);
}
