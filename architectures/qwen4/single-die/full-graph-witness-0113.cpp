// SPDX-License-Identifier: MIT
// Actual pinned GGML constructor graph, metadata only, no model or dispatch.
#include "k80-full-graph38.hpp"
#include <cstdio>
using namespace k80_graph38;
int failures=0,checks=0;
void check(bool ok,const char* name){++checks;if(!ok){std::fprintf(stderr,"FAIL %s\n",name);++failures;}}
struct Fixture {
    ggml_context* ctx=ggml_init({8*1024*1024,nullptr,true});
    ggml_cgraph* graph=nullptr;
    T *gate=nullptr,*up=nullptr,*down=nullptr,*out=nullptr,*act=nullptr,*ids=nullptr,*extra=nullptr;
    Fixture(bool external=false,bool output_flag=false){
        ggml_set_compute_type(ctx,GGML_TYPE_F32);
        T* input=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,2048,1,1);
        ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,8,1);
        T* w1=ggml_new_tensor_3d(ctx,GGML_TYPE_Q6_K,2048,512,256);
        T* w2=ggml_new_tensor_3d(ctx,GGML_TYPE_Q6_K,2048,512,256);
        T* w3=ggml_new_tensor_3d(ctx,GGML_TYPE_Q8_0,512,2048,256);
        gate=ggml_mul_mat_id_ext(ctx,w1,input,ids,nullptr,nullptr);
        up=ggml_mul_mat_id_ext(ctx,w2,input,ids,nullptr,nullptr);
        act=ggml_swiglu_split(ctx,gate,up);
        down=ggml_mul_mat_id_ext(ctx,w3,act,ids,nullptr,nullptr);
        T* weights=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,1,8,1);
        T* weighted=ggml_mul(ctx,down,weights);
        T* views[8]{};
        for(int i=0;i<8;++i)views[i]=ggml_view_2d(ctx,weighted,2048,1,weighted->nb[2],i*weighted->nb[1]);
        out=views[0];for(int i=1;i<8;++i)out=ggml_add(ctx,out,views[i]);
        ggml_set_name(gate,"ffn_moe_gate-38");ggml_set_name(up,"ffn_moe_up-38");
        ggml_set_name(down,"ffn_moe_down-38");ggml_set_name(out,"ffn_moe_out-38");
        if(output_flag)ggml_set_output(act);
        graph=ggml_new_graph_custom(ctx,4096,false);
        ggml_build_forward_expand(graph,out);
        if(external){extra=ggml_dup(ctx,gate);ggml_build_forward_expand(graph,extra);}
    }
    ~Fixture(){ggml_free(ctx);}
};
int main(){
    auto unknown=[](const T* t){return t->buffer?-3:-1;};
    {
        Fixture f;Receipt r;uint64_t id=sequence();
        check(capture(r,f.graph,id),"actual full original graph capture");
        check(r.captured&&r.anchors[3]>=r.first&&r.nodes.size()==size_t(ggml_graph_n_nodes(f.graph)),"all original graph node identities captured");
        check(r.external_intermediate==0&&r.intermediate_outputs==0,"ordinary no external intermediate consumer or output");
        bool no_data=true;for(const auto& x:r.labels)no_data=no_data&&!x.identity->data;
        check(no_data,"actual native context no allocation");
        const int gate=find_label(r,f.gate), ids=find_label(r,f.ids);int gate_ref=0,ids_ref=0,views=0;
        for(const auto& e:r.edges){gate_ref+=e.label==gate;ids_ref+=e.label==ids;views+=e.slot==view_slot;}
        check(gate_ref==1&&ids_ref==3&&views>=8,"actual complete original source slots and view-parent consumers");
        check(r.labels[gate].meta.type==GGML_TYPE_F32,"actual F32 stage metadata");
        auto p=compare_after(r,f.graph,id,1,unknown);
        check(p.paired&&p.changed.empty()&&p.new_original_edges.empty()&&p.changed_metadata_labels.empty(),"unchanged graph pairs cleanly without claiming custody");
        check(p.anchor_weights.size()==3&&p.anchor_weights[0].post_original==find_label(r,f.gate->src[0])&&
              p.anchor_weights[0].host_buffer==-1,"unchanged actual weight references recorded; no allocated backing");
        check(!compare_after(r,f.graph,id,1,unknown).paired,"single-use receipt retires");
        std::printf("ordinary nodes=%zu labels=%zu edges=%zu gate=%d ids=%d view_edges=%d\n",r.nodes.size(),r.labels.size(),r.edges.size(),gate_ref,ids_ref,views);
    }
    {
        Fixture f(true,true);Receipt r;uint64_t id=sequence();
        check(capture(r,f.graph,id),"actual full graph containing external branch");
        check(r.external_intermediate>=1&&r.intermediate_outputs==1,"external actual consumer and intermediate output flag recorded");
        int gate=find_label(r,f.gate),idx=r.node_ord.at(f.extra);bool found=false;
        for(auto e:r.edges)found|=e.label==gate&&e.node==idx&&e.slot==0;
        check(found&&idx>r.last,"original complete graph sees consumer outside routed span");
        log_original(stdout,r);
        // Controlled metadata rewrite only: actual native tensor object,
        // not a real scheduler copy. Two consumers use the same new ID object.
        T* copy=ggml_dup_tensor(f.ctx,f.ids);f.gate->src[2]=copy;f.up->src[2]=copy;
        f.act->op_params[GGML_MAX_OP_PARAMS/sizeof(int32_t)-1]^=1; // deliberately alter a later real metadata word
        Post p=compare_after(r,f.graph,id,2,unknown);
        check(p.paired&&p.changed.size()==2,"post comparison identifies two actual source-pointer changes");
        check(p.changed[0].post_other==p.changed[1].post_other&&p.changed[0].post_original==-2&&
              p.changed[0].post_graph_node==-1&&p.changed[0].host_buffer==-1,"same provisional new reference, not claimed scheduler copy");
        check(p.changed_metadata_labels.size()==1&&p.changed_metadata_labels[0]==find_label(r,f.act),"actual later parameter word mutation reported");
        log_post(stdout,r,p);
    }
    {
        Fixture f;Receipt r;uint64_t id=sequence();
        check(capture(r,f.graph,id),"second actual native graph");
        f.gate->src[0]=f.up->src[0];
        Post p=compare_after(r,f.graph,id,1,unknown);
        check(p.paired&&p.changed.size()==1&&p.changed[0].post_original==find_label(r,f.up->src[0])&&p.new_original_edges.size()==1,
              "replacement by another original label and new direct consumer are distinguished");
        check(p.anchor_weights.size()==3&&p.anchor_weights[0].post_original==find_label(r,f.up->src[0]),
              "projection weight post source is visible even without immutable custody");
    }
    {
        Fixture f;Receipt r;uint64_t id=sequence();
        check(capture(r,f.graph,id),"fresh graph count control");
        T* extra=ggml_dup(f.ctx,f.out);ggml_build_forward_expand(f.graph,extra);
        check(!compare_after(r,f.graph,id,1,unknown).paired,"changed full graph node count refuses");
    }
    {
        Fixture f;Fixture foreign;Receipt r;uint64_t id=sequence();
        check(capture(r,f.graph,id),"foreign graph control capture");
        check(!compare_after(r,foreign.graph,id,1,unknown).paired,"different same-shaped graph refuses");
        check(!compare_after(r,f.graph,id,1,unknown).paired,"wrong pairing retires original receipt");
    }
    {
        Fixture f;Receipt r;uint64_t id=sequence();
        ggml_set_name(f.up,"ffn_moe_gate-38");
        check(!capture(r,f.graph,id)&&std::strcmp(r.reason,"duplicate_anchor")==0,"duplicate anchor refuses");
    }
    {
        Fixture f;Receipt r;uint64_t id=sequence();ggml_set_name(f.up,"different");
        check(!capture(r,f.graph,id)&&std::strcmp(r.reason,"missing_anchor")==0,"missing anchor refuses");
    }
    std::printf("FULL_GRAPH native metadata %d/%d checks passed; no model, allocation, compute or scheduler execution\n",checks-failures,checks);
    return failures?1:0;
}
