// GraniteMoeParallelExperts stores [expert,out,in]; HF's reference operator
// chunks the fused output in half, applying SiLU to the FIRST (gate) half.
QVector<Spec> graniteSlot(const Model&m,const Binding&b,int slot,const QMap<QString,Tensor>&map,QVector<QVector<Spec>>*all=nullptr){
    require(b.layout=="stacked"&&b.precision!="NVFP4","Granite fused storage needs a plain floating-point stacked binding");
    const auto layer=QString("model.layers.%1.").arg(b.layer),prefix=layer+"block_sparse_moe.";
    const QString in=prefix+"input_linear.weight",out=prefix+"output_linear.weight",gate=prefix+"router.layer.weight";
    const QSet<QString> names{in,out,gate};
    for(auto i=map.constBegin();i!=map.constEnd();++i){
        require(!i.key().startsWith(layer+"mlp."),"Ambiguous layer contains two different expert operators");
        require(!i.key().startsWith(prefix)||names.contains(i.key()),"Unsupported Granite expert operator/sidecar: "+i.key());
    }
    require(map.contains(in)&&map.contains(out)&&map.contains(gate),"Missing Granite fused input/output/router dependency");
    const auto&x=map.constFind(in).value();const auto&y=map.constFind(out).value();const auto&r=map.constFind(gate).value();
    const U64 e=b.count,h=b.hidden,f=b.intermediate;
    require(x.dtype==b.precision&&y.dtype==b.precision&&x.shape==QVector<U64>{e,2*f,h}&&y.shape==QVector<U64>{e,h,f},"Granite packed expert type or axes do not match trusted binding");
    require(QStringList{"F32","F16","BF16"}.contains(r.dtype)&&r.shape==QVector<U64>{e,h},"Granite router type or axes do not match trusted binding");
    auto s=specs(b);require(s.size()==3,"Granite fused transport expects three plain projections");
    auto resolve=[&](int idx){auto parts=s;for(auto&part:parts){const U64 length=part.size;
        require(x.bytes==multiply(2*e,length,"Granite input payload")&&y.bytes==multiply(e,length,"Granite output payload"),"Fused input/output is incomplete");
        if(part.role=="gate.weight")part.offset=x.offset+U64(idx)*2*length;
        else if(part.role=="up.weight")part.offset=x.offset+U64(idx)*2*length+length;
        else if(part.role=="down.weight")part.offset=y.offset+U64(idx)*length;
        else throw Error("Unexpected Granite role");
        part.storedName=part.role=="down.weight"?out:in;
        require(part.offset<=m.fileBytes&&part.size<=m.fileBytes-part.offset,"Fused projection outside source file");
    }return parts;};
    if(all){all->reserve(b.count);for(int i=0;i<b.count;++i)all->append(resolve(i));return all->at(slot);}return resolve(slot);
}
