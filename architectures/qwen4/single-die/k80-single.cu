// Kepler Q8_0 ? Q8_0 exact packed block products, fp32 reduction.
__device__ float f16(unsigned b) {
    unsigned e=(b>>10)&31u,m=b&1023u;
    float v=e==0?ldexpf((float)m,-24):e==31?__uint_as_float(0x7f800000u|(m<<13)):__uint_as_float(((e+112u)<<23)|(m<<13));
    return b>>15?-v:v;
}
extern "C" __global__ void k80_q8_dot(const unsigned char *w,const unsigned char *x,float *out,int nb) {
    int row=blockIdx.x,lane=threadIdx.x;
    float s=0;
    for(int b=lane;b<nb;b+=blockDim.x) {
        const unsigned char *p=w+(row*nb+b)*34,*q=x+b*34;
        int dot=0; for(int k=2;k<34;k++) dot+=(int)(signed char)p[k]*(int)(signed char)q[k];
        s+=(float)dot*(f16(p[0]|((unsigned)p[1]<<8))*f16(q[0]|((unsigned)q[1]<<8)));
    }
    __shared__ float a[128]; a[lane]=s; __syncthreads();
    for(int d=64;d;d>>=1) { if(lane<d) a[lane]+=a[lane+d]; __syncthreads(); }
    if(lane==0) out[row]=a[0];
}
