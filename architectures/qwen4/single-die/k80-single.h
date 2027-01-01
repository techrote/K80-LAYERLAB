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
typedef int (WINAPI * k80_push)(void *);
typedef int (WINAPI * k80_pop)(void **);
static SRWLOCK k80_lock=SRWLOCK_INIT;
static struct {
    const void * owner;
    HMODULE lib;
    void * ctx,*mod,*kernel;
    k80ptr dw,dx,dout;
    size_t wb,xb,ob;
    unsigned char * snapshot;
    char * path;
    char bus[32],gpu[128];
    int ordinal;
    k80_destroy destroy;
    k80_pop pop;
} k80_slot;
static double k80_ms(void) {
    LARGE_INTEGER q,f; QueryPerformanceCounter(&q); QueryPerformanceFrequency(&f);
    return 1000.0*(double)q.QuadPart/(double)f.QuadPart;
}
// Caller holds lock and has popped our CUDA context, if it was current.
// Destroy releases all device allocations/module in this private context.
static void k80_drop_locked(void) {
    if(k80_slot.ctx && k80_slot.destroy) {
        int rc=k80_slot.destroy(k80_slot.ctx);
        if(rc) fprintf(stderr,"K80_SINGLE context destroy rc=%d\n",rc);
    }
    if(k80_slot.lib) FreeLibrary(k80_slot.lib);
    free(k80_slot.snapshot); free(k80_slot.path);
    memset(&k80_slot,0,sizeof(k80_slot));
}
static void k80_release_owner(const void * owner) {
    AcquireSRWLockExclusive(&k80_lock);
    if(k80_slot.owner==owner) k80_drop_locked();
    ReleaseSRWLockExclusive(&k80_lock);
}
static bool k80_q8_gpu(const void * owner,const char * ptx,const void * w,const void * x,float * out,int nb,int rows) {
    int rc=0,n=0,dev=-1,major=0,minor=0; bool ok=false,pushed=false,cold=false,uploaded=false;
    size_t xb=(size_t)nb*34,wb=xb*(size_t)rows,ob=(size_t)rows*sizeof(float);
    const char * stage="entry"; void * popped=NULL;
    double start=k80_ms(),t=start,context_ms=0,alloc_ms=0,weight_ms=0,activation_ms=0,launch_ms=0,sync_ms=0,output_ms=0;
    AcquireSRWLockExclusive(&k80_lock);
    if(k80_slot.ctx && (k80_slot.owner!=owner || strcmp(k80_slot.path,ptx) ||
        k80_slot.wb!=wb || k80_slot.xb!=xb || k80_slot.ob!=ob)) k80_drop_locked();
    cold=!k80_slot.ctx;
    if(!k80_slot.lib) k80_slot.lib=LoadLibraryW(L"nvcuda.dll");
    if(!k80_slot.lib){stage="nvcuda.dll";rc=-1;goto done;}
#define K80_SYM(var,typ,api) typ var=(typ)GetProcAddress(k80_slot.lib,api); if(!var){stage=api;rc=-1;goto done;}
    K80_SYM(init,k80_init,"cuInit"); K80_SYM(count,k80_count,"cuDeviceGetCount"); K80_SYM(get,k80_get,"cuDeviceGet");
    K80_SYM(cap,k80_cap,"cuDeviceComputeCapability"); K80_SYM(name,k80_name,"cuDeviceGetName"); K80_SYM(pci,k80_name,"cuDeviceGetPCIBusId");
    K80_SYM(create,k80_create,"cuCtxCreate_v2"); K80_SYM(destroy,k80_destroy,"cuCtxDestroy_v2");
    K80_SYM(push,k80_push,"cuCtxPushCurrent_v2"); K80_SYM(pop,k80_pop,"cuCtxPopCurrent_v2");
    K80_SYM(load,k80_load,"cuModuleLoad"); K80_SYM(fn,k80_fn,"cuModuleGetFunction");
    K80_SYM(alloc,k80_alloc,"cuMemAlloc_v2"); K80_SYM(h2d,k80_h2d,"cuMemcpyHtoD_v2"); K80_SYM(d2h,k80_d2h,"cuMemcpyDtoH_v2");
    K80_SYM(launch,k80_launch,"cuLaunchKernel"); K80_SYM(sync,k80_sync,"cuCtxSynchronize");
#undef K80_SYM
#define K80_CALL(call) do {stage=#call;rc=(call);if(rc)goto done;} while(0)
    if(cold){
        k80_slot.destroy=destroy; k80_slot.pop=pop;
        K80_CALL(init(0)); K80_CALL(count(&n));
        for(int i=0;i<n;i++){
            int d; if(get(&d,i)||cap(&major,&minor,d)||name(k80_slot.gpu,sizeof(k80_slot.gpu),d)||pci(k80_slot.bus,sizeof(k80_slot.bus),d))continue;
            if(major==3&&minor==7&&strstr(k80_slot.gpu,"K80")&&!_stricmp(k80_slot.bus,"0000:0B:00.0")){
                dev=d;k80_slot.ordinal=i;break;
            }
        }
        if(dev<0){stage="selected_pci_unavailable";rc=-1;goto done;}
        K80_CALL(create(&k80_slot.ctx,0,dev)); pushed=true;
        K80_CALL(load(&k80_slot.mod,ptx)); K80_CALL(fn(&k80_slot.kernel,k80_slot.mod,"k80_q8_dot"));
        context_ms=k80_ms()-t;t=k80_ms();
        k80_slot.snapshot=(unsigned char *)malloc(wb); k80_slot.path=(char *)malloc(strlen(ptx)+1);
        if(!k80_slot.snapshot||!k80_slot.path){stage="host_alloc";rc=-1;goto done;}
        strcpy(k80_slot.path,ptx); k80_slot.owner=owner; k80_slot.wb=wb;k80_slot.xb=xb;k80_slot.ob=ob;
        K80_CALL(alloc(&k80_slot.dw,wb));K80_CALL(alloc(&k80_slot.dx,xb));K80_CALL(alloc(&k80_slot.dout,ob));
        alloc_ms=k80_ms()-t;
    } else {
        K80_CALL(push(k80_slot.ctx)); pushed=true;context_ms=k80_ms()-t;
    }
    // Exact byte validation avoids pointer reuse, in-place weight edits and stale device weights.
    t=k80_ms();
    if(cold||memcmp(k80_slot.snapshot,w,wb)){
        K80_CALL(h2d(k80_slot.dw,w,wb)); memcpy(k80_slot.snapshot,w,wb);uploaded=true;
    }
    weight_ms=k80_ms()-t;t=k80_ms();
    K80_CALL(h2d(k80_slot.dx,x,xb));activation_ms=k80_ms()-t;t=k80_ms();
    {void * args[]={&k80_slot.dw,&k80_slot.dx,&k80_slot.dout,&nb};K80_CALL(launch(k80_slot.kernel,rows,1,1,128,1,1,0,NULL,args,NULL));}
    launch_ms=k80_ms()-t;t=k80_ms();
    K80_CALL(sync());sync_ms=k80_ms()-t;t=k80_ms();
    K80_CALL(d2h(out,k80_slot.dout,ob));output_ms=k80_ms()-t;ok=true;
done:
    if(pushed){
        int prc=k80_slot.pop(&popped);
        if(prc||popped!=k80_slot.ctx){ok=false;stage="context_pop";rc=prc?prc:-1;}
    }
    if(ok)fprintf(stderr,"K80_SINGLE executed CUDA ordinal=%d pci=%s name=%s weights=%zu activation=%zu output=%zu cold=%d upload=%d context_ms=%.3f alloc_ms=%.3f weight_validate_copy_ms=%.3f activation_copy_ms=%.3f launch_ms=%.3f sync_ms=%.3f output_copy_ms=%.3f total_ms=%.3f\n",k80_slot.ordinal,k80_slot.bus,k80_slot.gpu,wb,xb,ob,cold,uploaded,context_ms,alloc_ms,weight_ms,activation_ms,launch_ms,sync_ms,output_ms,k80_ms()-start);
    else fprintf(stderr,"K80_SINGLE CUDA failure stage=%s rc=%d; CPU fallback\n",stage,rc);
    if(!ok||!owner)k80_drop_locked();
    ReleaseSRWLockExclusive(&k80_lock);
    return ok;
#undef K80_CALL
}
#ifndef K80_STANDALONE_FIXTURE

// QKV0 experiment: exact 26.7 MB Q8_0 fused QKV/gate operator, one slot only.
// Opt-in selection avoids evicting prior HC residency every token.
enum { K80_QKV_N=2048,K80_QKV_ROWS=12288,K80_QKV_PACKED=2176,K80_QKV_MAX_THREADS=64 };
struct k80_qkv_work {
    unsigned char packed[K80_QKV_PACKED];
    float got[K80_QKV_ROWS];
    float maxerr[K80_QKV_MAX_THREADS];
    int bad[K80_QKV_MAX_THREADS],crop[K80_QKV_MAX_THREADS];
    bool ok;
    double oracle_start;
};
static bool k80_qkv_match(const struct ggml_compute_params * params,struct ggml_tensor *dst) {
    const struct ggml_tensor *w=dst->src[0],*x=dst->src[1];
    return !params->use_ref&&w&&x&&!strcmp(w->name,"blk.0.attn_qkv_gate.weight")&&
        w->type==GGML_TYPE_Q8_0&&w->ne[0]==K80_QKV_N&&w->ne[1]==K80_QKV_ROWS&&w->ne[2]==1&&w->ne[3]==1&&
        x->ne[0]==K80_QKV_N&&x->ne[1]==1&&x->ne[2]==1&&x->ne[3]==1&&
        dst->ne[0]==K80_QKV_ROWS&&dst->ne[1]==1&&dst->ne[2]==1&&dst->ne[3]==1&&
        (x->type==GGML_TYPE_F32||x->type==GGML_TYPE_BF16)&&(dst->type==GGML_TYPE_F32||dst->type==GGML_TYPE_BF16)&&
        ggml_is_contiguous(w)&&ggml_is_contiguous(x)&&ggml_is_contiguous(dst)&&!dst->src[2]&&
        ggml_get_op_params_i32(dst,1)!=GGML_HINT_SRC0_IS_HADAMARD&&params->wdata&&params->wsize>=sizeof(void *)&&
        params->nth>0&&params->nth<=K80_QKV_MAX_THREADS;
}
static bool k80_qkv_try(const struct ggml_compute_params *params,struct ggml_tensor *dst,const char *ptx) {
    if(!k80_qkv_match(params,dst))return false;
    const struct ggml_tensor *w=dst->src[0],*x=dst->src[1];
    struct k80_qkv_work *work=NULL;
    unsigned char *shared=(unsigned char*)params->wdata;
    const int ith=params->ith,nth=params->nth;
    if(ith==0){
        work=(struct k80_qkv_work*)calloc(1,sizeof(*work));
        if(work){
            if(x->type==GGML_TYPE_BF16)ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t*)x->data,work->packed,K80_QKV_N,GGML_TYPE_Q8_0);
            else type_traits_cpu[GGML_TYPE_Q8_0].from_float((const float*)x->data,work->packed,K80_QKV_N);
            work->ok=k80_q8_gpu(getenv("K80_SINGLE_COLD")?NULL:params->threadpool,ptx,w->data,work->packed,work->got,64,K80_QKV_ROWS);
            work->oracle_start=k80_ms();
        }else fprintf(stderr,"K80_QKV host allocation failed; CPU fallback\n");
        memcpy(shared,&work,sizeof(work));
    }
    ggml_barrier(params->threadpool);
    memcpy(&work,shared,sizeof(work));
    if(work&&work->ok){
        // Every row gets an independent CPU dot; worker partitions do not overlap.
        const int begin=K80_QKV_ROWS*ith/nth,end=K80_QKV_ROWS*(ith+1)/nth;
        float maxerr=0;int bad=0,crop=0;
        for(int j=begin;j<end;j++){
            float ref=0;
            ggml_vec_dot_q8_0_q8_0(K80_QKV_N,&ref,0,(const char*)w->data+j*w->nb[1],0,work->packed,0,1);
            float err=fabsf(ref-work->got[j]);if(err>maxerr)maxerr=err;
            if(!isfinite(ref)||!isfinite(work->got[j])||err>1.0e-3f+1.0e-4f*fabsf(ref))bad++;
            if(dst->type==GGML_TYPE_BF16&&GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(ref))!=GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(work->got[j])))crop++;
        }
        work->maxerr[ith]=maxerr;work->bad[ith]=bad;work->crop[ith]=crop;
    }
    ggml_barrier(params->threadpool);
    if(ith==0){
        bool ok=work&&work->ok;
        if(ok){
            float maxerr=0;int bad=0,crop=0;
            for(int k=0;k<nth;k++){if(work->maxerr[k]>maxerr)maxerr=work->maxerr[k];bad+=work->bad[k];crop+=work->crop[k];}
            fprintf(stderr,"K80_SINGLE operator=%s activation=%d result=%d elements=%d max_abs=%g mismatch=%d bf16_crop_diff=%d oracle_ms=%.3f oracle_threads=%d\n",w->name,(int)x->type,(int)dst->type,K80_QKV_ROWS,(double)maxerr,bad,crop,k80_ms()-work->oracle_start,nth);
            ok=!bad;
            if(ok){
                if(dst->type==GGML_TYPE_F32)memcpy(dst->data,work->got,sizeof(work->got));
                else for(int j=0;j<K80_QKV_ROWS;j++)((ggml_bf16_t*)dst->data)[j]=GGML_FP32_TO_BF16(work->got[j]);
            }
        }
        free(work);*shared=(unsigned char)ok;
    }
    ggml_barrier(params->threadpool);
    const bool ok=*shared!=0;
    ggml_barrier(params->threadpool);
    return ok;
}
static bool k80_qkv_profile(const struct ggml_compute_params *params,struct ggml_tensor *dst) {
    return getenv("K80_QKV_PROFILE")&&k80_qkv_match(params,dst);
}

// Called only from the generic no-repack CPU backend. All threads enter same barriers.
static bool k80_single_try(const struct ggml_compute_params * params, struct ggml_tensor * dst){
    const struct ggml_tensor * w=dst->src[0],*x=dst->src[1];
    const char * ptx=getenv("K80_SINGLE_PTX");
    const char *target=getenv("K80_SINGLE_TARGET");
    if(target&&*target){
        if(!ptx||!*ptx||strcmp(target,"qkv0"))return false;
        return k80_qkv_try(params,dst,ptx);
    }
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
        bool ok=k80_q8_gpu(getenv("K80_SINGLE_COLD")?NULL:params->threadpool,ptx,w->data,packed,got,256,260);
        if(ok){
            double oracle_start=k80_ms();
            for(int j=0;j<260;j++){
                float ref=0; ggml_vec_dot_q8_0_q8_0(8192,&ref,0,(const char *)w->data+j*w->nb[1],0,packed,0,1);
                float err=fabsf(ref-got[j]); if(err>maxerr)maxerr=err;
                if(!isfinite(got[j])||!isfinite(ref)||err>1.0e-3f+1.0e-4f*fabsf(ref))bad++;
                if(dst->type==GGML_TYPE_BF16&&GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(ref))!=GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(got[j])))cropdiff++;
            }
            fprintf(stderr,"K80_SINGLE operator=%s activation=%d result=%d elements=260 max_abs=%g mismatch=%d bf16_crop_diff=%d oracle_ms=%.3f\n",w->name,(int)x->type,(int)dst->type,(double)maxerr,bad,cropdiff,k80_ms()-oracle_start);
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
#endif // K80_STANDALONE_FIXTURE
#endif
