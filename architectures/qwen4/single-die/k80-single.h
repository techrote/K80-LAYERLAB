// Opt-in one-die Qwen4 HC matmul witness. No CUDA dependency on the ordinary CPU path.
#if defined(_WIN32)
typedef unsigned long long k80ptr;
typedef int (WINAPI * k80_init)(unsigned);
typedef int (WINAPI * k80_count)(int *);
typedef int (WINAPI * k80_get)(int *, int);
typedef int (WINAPI * k80_cap)(int *, int *, int);
typedef int (WINAPI * k80_name)(char *, int, int);
typedef int (WINAPI * k80_create)(void **, unsigned, int);
typedef int (WINAPI * k80_destroy)(void *);
typedef int (WINAPI * k80_load)(void **, const char *);
typedef int (WINAPI * k80_fn)(void **, void *, const char *);
typedef int (WINAPI * k80_alloc)(k80ptr *, size_t);
typedef int (WINAPI * k80_free)(k80ptr);
typedef int (WINAPI * k80_h2d)(k80ptr, const void *, size_t);
typedef int (WINAPI * k80_d2h)(void *, k80ptr, size_t);
typedef int (WINAPI * k80_launch)(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **);
typedef int (WINAPI * k80_sync)(void);
static bool k80_q8_gpu(const char * ptx, const void * w,const void * x,float * out,int nb,int rows) {
    HMODULE lib=LoadLibraryW(L"nvcuda.dll");
    if (!lib) { fprintf(stderr,"K80_SINGLE no nvcuda.dll\n"); return false; }
#define K80_SYM(var,typ,api) typ var=(typ)GetProcAddress(lib,api); if(!var) {fprintf(stderr,"K80_SINGLE missing %s\n",api);FreeLibrary(lib);return false;}
    K80_SYM(init,k80_init,"cuInit"); K80_SYM(count,k80_count,"cuDeviceGetCount"); K80_SYM(get,k80_get,"cuDeviceGet");
    K80_SYM(cap,k80_cap,"cuDeviceComputeCapability"); K80_SYM(name,k80_name,"cuDeviceGetName"); K80_SYM(pci,k80_name,"cuDeviceGetPCIBusId");
    K80_SYM(create,k80_create,"cuCtxCreate_v2"); K80_SYM(destroy,k80_destroy,"cuCtxDestroy_v2");
    K80_SYM(load,k80_load,"cuModuleLoad"); K80_SYM(fn,k80_fn,"cuModuleGetFunction"); K80_SYM(mod_free,k80_destroy,"cuModuleUnload");
    K80_SYM(alloc,k80_alloc,"cuMemAlloc_v2"); K80_SYM(free_dev,k80_free,"cuMemFree_v2"); K80_SYM(h2d,k80_h2d,"cuMemcpyHtoD_v2"); K80_SYM(d2h,k80_d2h,"cuMemcpyDtoH_v2");
    K80_SYM(launch,k80_launch,"cuLaunchKernel"); K80_SYM(sync,k80_sync,"cuCtxSynchronize");
#undef K80_SYM
    void * ctx=NULL,*mod=NULL,*kernel=NULL; k80ptr dw=0,dx=0,do_=0;
    int rc=0,n=0,dev=-1,selected=-1,major=0,minor=0; char gpu[128]={0},bus[32]={0};
    size_t xb=(size_t)nb*34,wb=xb*(size_t)rows,ob=(size_t)rows*sizeof(float);
    const char * stage="init"; bool ok=false;
#define K80_CALL(call) do {stage=#call;rc=(call);if(rc)goto done;} while(0)
    K80_CALL(init(0)); K80_CALL(count(&n));
    for(int i=0;i<n;i++) {
        int d; if(get(&d,i)||cap(&major,&minor,d)||name(gpu,sizeof(gpu),d))continue;
        if(major==3&&minor==7&&strstr(gpu,"K80")) {dev=d;selected=i;break;}
    }
    if(selected<0){stage="device_select";rc=-1;goto done;}
    K80_CALL(pci(bus,sizeof(bus),dev)); K80_CALL(create(&ctx,0,dev)); K80_CALL(load(&mod,ptx)); K80_CALL(fn(&kernel,mod,"k80_q8_dot"));
    K80_CALL(alloc(&dw,wb));K80_CALL(alloc(&dx,xb));K80_CALL(alloc(&do_,ob));K80_CALL(h2d(dw,w,wb));K80_CALL(h2d(dx,x,xb));
    { void * args[]={&dw,&dx,&do_,&nb}; K80_CALL(launch(kernel,rows,1,1,128,1,1,0,NULL,args,NULL)); }
    K80_CALL(sync()); K80_CALL(d2h(out,do_,ob)); ok=true;
done:
    if(do_)free_dev(do_);if(dx)free_dev(dx);if(dw)free_dev(dw);if(mod)mod_free(mod);if(ctx)destroy(ctx); FreeLibrary(lib);
    if(ok)fprintf(stderr,"K80_SINGLE executed CUDA ordinal=%d pci=%s name=%s weights=%zu activation=%zu output=%zu\n",selected,bus,gpu,wb,xb,ob);
    else fprintf(stderr,"K80_SINGLE CUDA failure stage=%s rc=%d; CPU fallback\n",stage,rc);
    return ok;
#undef K80_CALL
}
// Called only from the generic no-repack CPU backend. All threads enter same barriers.
static bool k80_single_try(const struct ggml_compute_params * params, struct ggml_tensor * dst){
    const struct ggml_tensor * w=dst->src[0],*x=dst->src[1];
    const char * ptx=getenv("K80_SINGLE_PTX");
    if(!ptx||!*ptx||params->use_ref||!w||!x||strcmp(w->name,"blk.0.hc_attn_down_inject.weight")||
       w->type!=GGML_TYPE_Q8_0||w->ne[0]!=8192||w->ne[1]!=260||w->ne[2]!=1||w->ne[3]!=1||
       x->ne[0]!=8192||x->ne[1]!=1||x->ne[2]!=1||x->ne[3]!=1||dst->ne[0]!=260||dst->ne[1]!=1||dst->ne[2]!=1||dst->ne[3]!=1||
       (x->type!=GGML_TYPE_F32&&x->type!=GGML_TYPE_BF16)||(dst->type!=GGML_TYPE_F32&&dst->type!=GGML_TYPE_BF16)||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(x)||!ggml_is_contiguous(dst)||dst->src[2]||!params->wdata||params->wsize<8704) return false;
    unsigned char * status=(unsigned char *)params->wdata;
    if(params->ith==0){
        unsigned char packed[8704]; float got[260]; float maxerr=0.0f; int bad=0; int cropdiff=0;
        if(x->type==GGML_TYPE_BF16) ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *)x->data,packed,8192,GGML_TYPE_Q8_0);
        else type_traits_cpu[GGML_TYPE_Q8_0].from_float((const float *)x->data,packed,8192);
        bool ok=k80_q8_gpu(ptx,w->data,packed,got,256,260);
        if(ok){
            for(int j=0;j<260;j++){
                float ref=0; ggml_vec_dot_q8_0_q8_0(8192,&ref,0,(const char *)w->data+j*w->nb[1],0,packed,0,1);
                float err=fabsf(ref-got[j]); if(err>maxerr)maxerr=err;
                if(!isfinite(got[j])||!isfinite(ref)||err>1.0e-3f+1.0e-4f*fabsf(ref))bad++;
                if(dst->type==GGML_TYPE_BF16&&GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(ref))!=GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(got[j])))cropdiff++;
            }
            fprintf(stderr,"K80_SINGLE operator=%s activation=%d result=%d elements=260 max_abs=%g mismatch=%d bf16_crop_diff=%d\n",w->name,(int)x->type,(int)dst->type,(double)maxerr,bad,cropdiff);
            if(!bad){
                if(dst->type==GGML_TYPE_F32)memcpy(dst->data,got,sizeof(got));
                else for(int j=0;j<260;j++)((ggml_bf16_t *)dst->data)[j]=GGML_FP32_TO_BF16(got[j]);
            }else ok=false;
        }
        *status=(unsigned char)ok;
    }
    ggml_barrier(params->threadpool);
    const bool success=*status!=0;
    ggml_barrier(params->threadpool);
    return success;
}
#endif

