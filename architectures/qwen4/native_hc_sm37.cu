// Original FP32 Qwen4exp hyper-connection witness for Kepler sm_37.
// Token-major [T,4,H], stream-major H. Q8_0 rows are GGML's 34-byte blocks.
// No architecture or ggml registration: a bounded standalone operator proof.
#define HC 4
#define BLOCK 128
__device__ float sig(float x) {
    if (x >= 0.0f) return 1.0f/(1.0f+expf(-x));
    float e=expf(x); return e/(1.0f+e);
}
__device__ float fp16(unsigned short b) {
    unsigned sign=b>>15, e=(b>>10)&31u, m=b&1023u;
    // Full binary16 decoding, including zero/subnormal. Host refuses nonfinite scales.
    float v= e==0 ? ldexpf((float)m,-24) :
             e==31 ? __uint_as_float(0x7f800000u|(m<<13)) :
             __uint_as_float(((e+112u)<<23)|(m<<13));
    return sign ? -v : v;
}
extern "C" __global__ void hc_norm(const float *x,const float *gamma,float *xn,int h,float eps) {
    __shared__ float work[BLOCK];
    int stream=blockIdx.x, lane=threadIdx.x, off=stream*h;
    float maxabs=sqrtf(eps);
    for(int j=lane;j<h;j+=BLOCK) maxabs=fmaxf(maxabs,fabsf(x[off+j]));
    work[lane]=maxabs; __syncthreads();
    for(int d=BLOCK/2;d;d/=2) { if(lane<d) work[lane]=fmaxf(work[lane],work[lane+d]); __syncthreads(); }
    float scale=work[0]; __syncthreads();
    float acc=0.0f;
    for(int j=lane;j<h;j+=BLOCK) { float a=x[off+j]/scale; acc+=a*a; }
    work[lane]=acc; __syncthreads();
    for(int d=BLOCK/2;d;d/=2) { if(lane<d) work[lane]+=work[lane+d]; __syncthreads(); }
    float e=sqrtf(eps)/scale;
    float inv=rsqrtf(work[0]/h+e*e);
    for(int j=lane;j<h;j+=BLOCK) xn[off+j]=(x[off+j]/scale)*inv*gamma[(stream%HC)*h+j];
}
extern "C" __global__ void q8_project(const unsigned char *w,const float *x,float *out,int cols,int rows,float scale) {
    __shared__ float work[BLOCK];
    int row=blockIdx.x%rows, tok=blockIdx.x/rows, lane=threadIdx.x;
    const unsigned char *wrow=w+row*(cols/32)*34;
    float a=0.0f;
    for(int j=lane;j<cols;j+=BLOCK) {
        const unsigned char *blk=wrow+(j/32)*34;
        unsigned short s=(unsigned short)(blk[0]|((unsigned)blk[1]<<8));
        signed char q=(signed char)blk[2+(j%32)];
        a+=((float)q)*fp16(s)*x[tok*cols+j];
    }
    work[lane]=a; __syncthreads();
    for(int d=BLOCK/2;d;d/=2) { if(lane<d) work[lane]+=work[lane+d]; __syncthreads(); }
    if(lane==0) out[tok*rows+row]=work[0]*scale;
}
extern "C" __global__ void hc_silu(const float *all,float *latent,int rank,int rows,int nt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rank*nt) return;
    float a=all[(i/rank)*rows+(i%rank)];
    latent[i]=a*sig(a);
}
extern "C" __global__ void hc_pre(const float *xn,const float *gate,float *mixed,int h,int nt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h*nt) return;
    int tok=i/h,j=i%h;
    float a=0;
    for(int s=0;s<HC;s++) {
        int k=(tok*HC+s)*h+j;
        a+=xn[k]*sig(gate[k]);
    }
    mixed[i]=a/(float)HC;
}
extern "C" __global__ void hc_post(const float *res,const float *update,const float *all,float *out,int h,int rank,int rows,int nt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h*HC*nt) return;
    int tok=i/(h*HC),stream=(i/h)%HC,j=i%h;
    out[i]=res[i]+2.0f*sig(all[tok*rows+rank+stream])*update[tok*h+j];
}
