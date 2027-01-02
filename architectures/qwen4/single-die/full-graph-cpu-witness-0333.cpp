#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <cmath>
int main(int argc,char**argv){
    if(argc!=2)return 2;
    llama_backend_init();
    if(ggml_backend_dev_count()!=1 || ggml_backend_dev_type(ggml_backend_dev_get(0))!=GGML_BACKEND_DEVICE_TYPE_CPU){std::fprintf(stderr,"non_CPU_backend_refused\n");return 3;}
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto* model=llama_model_load_from_file(argv[1],mp);if(!model)return 4;
    const auto* vocab=llama_model_get_vocab(model);const char* prompt="The capital of France is";
    int n=-llama_tokenize(vocab,prompt,(int)std::strlen(prompt),nullptr,0,true,true);
    if(n<2||n>32)return 5;std::vector<llama_token> input(n);
    if(llama_tokenize(vocab,prompt,(int)std::strlen(prompt),input.data(),n,true,true)!=n)return 6;
    auto cp=llama_context_default_params();cp.n_ctx=128;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=12;cp.n_threads_batch=12;cp.no_perf=true;
    auto* ctx=llama_init_from_model(model,cp);if(!ctx)return 7;
    auto* batch=llama_batch_ext_init(ctx);auto* sampler=llama_sampler_init_greedy();
    int pos=0;llama_token next=0;const int nv=llama_vocab_n_tokens(vocab);
    for(int step=0;step!=3;++step){
        int count=step?1:n;llama_batch_ext_clear(batch);
        for(int i=0;i<count;++i){int idx=llama_batch_ext_add_token(batch,0,step?next:input[i]);llama_pos at=pos+i;llama_batch_ext_set_pos(batch,idx,&at);}
        llama_batch_ext_set_output_logits(batch,count-1,true);
        std::fprintf(stderr,"CPU_WITNESS begin step=%d tokens=%d position=%d phase=%s\n",step,count,pos,step?"decode_singleton":"short_prompt");std::fflush(stderr);
        int rc=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
        std::fprintf(stderr,"CPU_WITNESS end step=%d rc=%d\n",step,rc);if(rc)return 8;
        const float* logits=llama_get_logits_ith(ctx,-1);if(!logits)return 9;
        uint64_t fingerprint=14695981039346656037ULL;int finite=0;
        for(int i=0;i<nv;++i){uint32_t bits;std::memcpy(&bits,logits+i,4);finite+=std::isfinite(logits[i]);for(int b=0;b<4;++b){fingerprint^=(bits>>(8*b))&255;fingerprint*=1099511628211ULL;}}
        next=llama_sampler_sample(sampler,ctx,-1);std::printf("step=%d tokens=%d position=%d next_id=%d vocab=%d finite=%d logits_fnv64=%016llx\n",step,count,pos,next,nv,finite,(unsigned long long)fingerprint);std::fflush(stdout);
        if(llama_vocab_is_eog(vocab,next))return 10;pos+=count;
    }
    llama_sampler_free(sampler);llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
}