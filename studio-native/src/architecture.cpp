#include "core.hpp"
#include <limits>
namespace wl {
QStringList roleOrder(){return {"Embedding","Norm","Attention","Router","Expert","Shared","Shared gate","Feedforward","Scale","Output","Auxiliary","Other"};}

#include "catalog/catalog-classifier.inc"
void classifyTensor(Tensor&t){
    if(quickStoredExpert(t))return;
    QString n=t.name.toLower();
    t.layer=-1;t.expert=-1;t.scope="Unclassified";t.role="Other";t.roleEvidence="Unrecognized tensor name; no architecture claim";
    // GPT-NeoX has a distinct complete named grammar. Only the actual dense
    // projections are classified; never infer routing or an expert from shape.
    static const QRegularExpression neox(R"(^(gpt_neox)\.layers\.(\d+)\.(.+)$)");
    const auto nx=n.startsWith("gpt_neox.layers.")?neox.match(n):QRegularExpressionMatch{};
    const auto nxSet=[&](const QString&role,const QString&why){t.role=role;t.roleEvidence=why;};
    if(nx.hasMatch()){
        bool ok=false;const int ordinal=nx.captured(2).toInt(&ok);if(!ok){t.scope="Non-layer";return;}
        t.layer=ordinal;t.scope="Language layer";const auto tail=nx.captured(3);
        static const QRegularExpression nf(R"(^(?:input_layernorm|post_attention_layernorm)\.(?:weight|bias)$)");
        static const QRegularExpression att(R"(^attention\.(?:dense|query_key_value)\.(?:weight|bias)$)");
        static const QRegularExpression ff(R"(^mlp\.(?:dense_h_to_4h|dense_4h_to_h)\.(?:weight|bias)$)");
        if(nf.match(tail).hasMatch())nxSet("Norm","Explicit GPT-NeoX layer normalization");
        else if(att.match(tail).hasMatch())nxSet("Attention","Explicit GPT-NeoX fused QKV or output projection");
        else if(ff.match(tail).hasMatch())nxSet("Feedforward","Explicit GPT-NeoX dense FFN, not an expert");
        return;
    }
    if(n=="gpt_neox.embed_in.weight"||n=="embed_out.weight"||n=="gpt_neox.final_layer_norm.weight"||n=="gpt_neox.final_layer_norm.bias"){
        t.scope="Non-layer";if(n=="gpt_neox.embed_in.weight")nxSet("Embedding","Explicit GPT-NeoX embedding");
        else if(n=="embed_out.weight")nxSet("Output","Explicit GPT-NeoX vocabulary output");
        else nxSet("Norm","Explicit GPT-NeoX final layer norm");
        return;
    }
    // Scope must precede layer extraction. A multimodal tower can have its own layer 0.
    static const QRegularExpression aux("^(?:(?:model|transformer|language_model)\\.)?(?:vision|visual|vision_tower|vision_model|audio|audio_tower|image_newline|multi_modal_projector|mm_projector|mtp|engram|hyper_connection_mixer|ple)(?:\\.|$)");
    static const QRegularExpression lang("^(?:(?:model\\.)?layers|(?:model\\.)?decoder\\.layers|(?:model\\.)?transformer\\.(?:h|blocks)|(?:model\\.)?blocks|blk|h|(?:model\\.)?language_model\\.(?:model\\.)?layers)\\.(\\d+)\\.(.+)$");
    static const QRegularExpression scoped(R"(^(?:model\.)?(encoder|decoder)\.block\.(\d+)\.layer\.(\d+)\.(.+)$)");
    auto sm=scoped.match(n);bool isAux=aux.match(n).hasMatch();auto lm=lang.match(n);QString tail=n;
    if(isAux)t.scope="Auxiliary";
    else if(sm.hasMatch()){bool ok=false;const int block=sm.captured(2).toInt(&ok);if(ok){t.layer=block;t.scope=sm.captured(1)=="encoder"?"Encoder block":"Decoder block";tail=sm.captured(4);}}
    else if(lm.hasMatch()){bool ok=false;int layer=lm.captured(1).toInt(&ok);if(ok){t.layer=layer;t.scope="Language layer";tail=lm.captured(2);}}
    else t.scope="Non-layer";
    if(t.scope=="Encoder block"||t.scope=="Decoder block"){
        static const QRegularExpression routed(R"(^mlp\.experts\.expert_(\d+)\.(wi(?:_[01])?|wo)\.weight$)");
        static const QRegularExpression attn(R"(^(?:selfattention|encdecattention)\.(?:q|k|v|o|relative_attention_bias)\.weight$)");
        static const QRegularExpression dense(R"(^mlp\.(?:wi(?:_[01])?|wo)\.weight$)");
        static const QRegularExpression t5ff(R"(^densereludense\.(wi|wi_0|wi_1|wo)\.weight$)");
        auto ex=routed.match(tail);
        if(tail=="layer_norm.weight"){t.role="Norm";t.roleEvidence="Scoped block layer normalization";}
        else if(tail=="mlp.router.classifier.weight"||tail=="mlp.router.classifier.bias"){t.role="Router";t.roleEvidence="Scoped Switch-style router classifier";}
        else if(ex.hasMatch()){bool ok=false;int id=ex.captured(1).toInt(&ok);if(ok){t.role="Expert";t.expert=id;t.roleEvidence="Explicit Switch-style expert ID and projection";}}
        else if(attn.match(tail).hasMatch()){t.role="Attention";t.roleEvidence="Scoped self/cross-attention tensor";}
        else if(t5ff.match(tail).hasMatch()){t.role="Feedforward";t.roleEvidence="Explicit scoped T5 DenseReluDense projection (not an expert)";}
        else if(dense.match(tail).hasMatch()){t.role="Feedforward";t.roleEvidence="Scoped dense feed-forward projection";}
        return;
    }
    if(t.scope=="Language layer"&&(tail=="block_sparse_moe.input_linear.weight"||tail=="block_sparse_moe.output_linear.weight")){
        t.role="Expert";t.roleEvidence="Explicit Granite-style packed expert projection name; no individual slot inferred";return;
    }
    const auto tokens=tail.split('.',Qt::SkipEmptyParts);
    const QString last=tokens.isEmpty()?QString():tokens.last();
    // Match complete components, not arbitrary substrings such as "headroom" or "normative".
    auto matchToken=[&](const QRegularExpression&r){for(const auto&token:tokens)if(r.match(token).hasMatch())return true;return false;};
    auto set=[&](const QString&r,const QString&reason){t.role=r;t.roleEvidence=reason;};
    static const QRegularExpression scale("^(?:weight_scale(?:_2|_inv)?|input_scale|scale_inv|scale|scales|zero_point|zero_points|qzeros|hc_attn_scale|hc_ffn_scale|post_attention_residual_scale)$");
    static const QRegularExpression norm("^(?:(?:[a-z0-9]+_)*(?:norm|layernorm|rmsnorm)(?:_[a-z0-9]+)*|norm[12]|ln_[12f]|ln_f)$");
    static const QRegularExpression expertId("(?:^|\\.)experts?\\.(\\d+)(?:\\.|$)");
    static const QRegularExpression shared("^(?:shared_experts?|ffn_(?:gate|up|down)_shexp)$");
    static const QRegularExpression expert("^(?:experts?|ffn_(?:gate_up|gate|up|down)_exps|gate_up_proj_exps)$");
    static const QRegularExpression router("^(?:router|router_bias|router_weight|ffn_gate_inp|exp_probs_b|e_score_correction_bias|gate_kernel)$");
    static const QRegularExpression routerPath("^(?:mlp|ffn|block_sparse_moe|feed_forward)\\.(?:gate|router|gate_kernel)(?:\\.(?:weight|bias))?$");
    static const QRegularExpression attention("^(?:self_attn|self_attention|attention|attn|attn_(?:q|k|v|qkv|output|q_a|q_b|kv_a|kv_b)|(?:q|k|v|o|out|qkv|q_a|q_b|kv_a|kv_b)_proj|wq|wk|wv|wo|wq_a|wq_b|wkv|wo_a|linear_attn|in_proj_qkv)$");
    static const QRegularExpression feed("^(?:ffn_(?:gate|up|down)|gate_proj|up_proj|down_proj|fc1|fc2|w1|w2|w3|c_fc|c_proj)$");
    static const QRegularExpression embedding("^(?:(?:model|transformer)\\.)?(?:token_embd|embed_tokens|tok_embeddings|wte|position_embeddings|wpe)(?:\\.(?:weight|bias))?$");
    static const QRegularExpression output("^(?:(?:model|transformer)\\.)?(?:lm_head|output|classifier|head)(?:\\.(?:weight|bias))?$");
    if(t.layer>=0){auto match=expertId.match(tail);bool ok=false;if(match.hasMatch()){int n=match.captured(1).toInt(&ok);if(ok)t.expert=n;}}
    // Explicit sidecar role is independent of its enclosing operator.
    if(scale.match(last).hasMatch()){set("Scale","Exact terminal scale/zero-point token");return;}
    if(matchToken(norm)){set("Norm","Recognized normalization token takes precedence over attention");return;}
    if(isAux){set("Auxiliary","Recognized non-language tower prefix");return;}
    if(t.layer>=0){

        if(tokens.contains("ffn_gate_inp_shexp")||tokens.contains("shared_expert_gate")){set("Shared gate","Explicit gate for the shared expert; not the routed expert selector");return;}
        if(matchToken(shared)){set("Shared","Explicit shared-expert tensor token");return;}
        if(matchToken(expert)||t.expert>=0){set("Expert","Explicit routed-expert id or packed expert token");return;}
        if(matchToken(router)||routerPath.match(tail).hasMatch()){set("Router","Recognized router path or exact router token");return;}
        if(matchToken(attention)){set("Attention","Recognized attention module/projection token");return;}
        if(matchToken(feed)){set("Feedforward","Recognized feed-forward projection token");return;}
        // A layer number alone is not evidence of the operator.
        return;
    }
    if(embedding.match(n).hasMatch()){set("Embedding","Recognized global embedding tensor");return;}
    if(output.match(n).hasMatch()){set("Output","Recognized global output tensor");return;}
}
}
