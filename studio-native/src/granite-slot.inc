// GraniteMoeParallelExperts and packed 3D block_sparse_moe experts store [expert,out,in];
// HF's reference operator chunks the fused gate_up output in half, applying SiLU to the FIRST (gate) half.
QVector<Spec> graniteSlot(const Model&m,const Binding&b,int slot,const QMap<QString,Tensor>&map,QVector<QVector<Spec>>*all=nullptr){
    require(b.layout=="stacked"||b.layout=="fused","Granite fused storage needs a stacked or fused binding");
    const auto layer=QString("model.layers.%1.").arg(b.layer),prefix=layer+"block_sparse_moe.";
    auto findFirst=[&](const QStringList&candidates)->QString{
        for(const auto&c:candidates)if(map.contains(c))return c;
        return {};
    };
    const QString gate=findFirst({prefix+"router.layer.weight",prefix+"gate.weight"});
    const QString in=findFirst({prefix+"input_linear.weight",prefix+"experts.gate_up_proj.weight",prefix+"experts.gate_up_proj"});
    const QString out=findFirst({prefix+"output_linear.weight",prefix+"experts.down_proj.weight",prefix+"experts.down_proj"});
    require(!in.isEmpty()&&!out.isEmpty()&&!gate.isEmpty(),"Missing Granite fused input/output/router dependency");
    const bool qwenStyle=in.contains("gate_up_proj");
    const QString inBase=in.endsWith(".weight")?in.left(in.size()-7):in;
    const QString outBase=out.endsWith(".weight")?out.left(out.size()-7):out;
    QSet<QString> names{in,out,gate};
    const bool isFp4=b.precision=="NVFP4"||b.precision=="FP4";
    const bool isMx=b.precision=="MXFP4";
    QString inScale,outScale,inScale2,outScale2,inInput,outInput;
    if(isFp4||isMx){
        inScale=findFirst({inBase+".weight_scale",inBase+"_scale"});
        outScale=findFirst({outBase+".weight_scale",outBase+"_scale"});
        require(!inScale.isEmpty()&&!outScale.isEmpty(),"Missing quantized fused weight_scale sidecar");
        names.insert(inScale);names.insert(outScale);
    }
    if(isFp4){
        inScale2=findFirst({inBase+".weight_scale_2",inBase+"_scale_2"});
        outScale2=findFirst({outBase+".weight_scale_2",outBase+"_scale_2"});
        inInput=findFirst({inBase+".input_scale",inBase+"_input_scale"});
        outInput=findFirst({outBase+".input_scale",outBase+"_input_scale"});
        require(!inScale2.isEmpty()&&!outScale2.isEmpty()&&!inInput.isEmpty()&&!outInput.isEmpty(),"Missing FP4 fused scale_2 or input_scale sidecar");
        names.insert(inScale2);names.insert(outScale2);names.insert(inInput);names.insert(outInput);
    }
    for(auto i=map.constBegin();i!=map.constEnd();++i){
        require(!i.key().startsWith(layer+"mlp."),"Ambiguous layer contains two different expert operators");
        if(i.key().startsWith(prefix)&&!names.contains(i.key())){
            const bool sharedOk=i.key().startsWith(prefix+"shared_expert");
            require(sharedOk,"Unsupported Granite expert operator/sidecar: "+i.key());
        }
    }
    const auto&x=map.constFind(in).value();const auto&y=map.constFind(out).value();const auto&r=map.constFind(gate).value();
    const U64 e=b.count,h=b.hidden,f=b.intermediate;
    const QString wDtype=(isFp4||isMx)?QStringLiteral("U8"):b.precision;
    const QVector<U64> xShape=(isFp4||isMx)?QVector<U64>{e,2*f,h/2}:QVector<U64>{e,2*f,h};
    const QVector<U64> yShape=(isFp4||isMx)?QVector<U64>{e,h,f/2}:QVector<U64>{e,h,f};
    require(x.dtype==wDtype&&y.dtype==wDtype&&x.shape==xShape&&y.shape==yShape,"Granite packed expert type or axes do not match trusted binding");
    require(QStringList{"F32","F16","BF16"}.contains(r.dtype)&&r.shape==QVector<U64>{e,h},"Granite router type or axes do not match trusted binding");
    auto shardBound=[&](const Tensor&t)->U64{return t.shard>=0?m.shards[t.shard].bytes:m.fileBytes;};
    auto shardLabel=[&](const Tensor&t)->QString{return t.shard>=0?m.shards[t.shard].name:QString();};
    auto s=specs(b);
    auto resolve=[&](int idx){
        auto parts=s;
        for(auto&part:parts){
            const U64 length=part.size;
            const bool isDown=part.role.startsWith("down.");
            const bool isUp=part.role.startsWith("up.");
            const QString suffix=part.role.mid(part.role.indexOf('.')+1);
            const Tensor*src=nullptr;
            if(suffix=="weight"){
                src=isDown?&y:&x;
                require(isDown?(src->bytes==multiply(e,length,"Fused output payload")):(src->bytes==multiply(2*e,length,"Fused input payload")),"Fused input/output is incomplete");
                part.offset=src->offset+(isDown?U64(idx)*length:U64(idx)*2*length+(isUp?length:0));
            }else if(suffix=="weight_scale"){
                src=&map.constFind(isDown?outScale:inScale).value();
                const QVector<U64> expected=isDown?QVector<U64>{e,part.shape[0],part.shape[1]}:QVector<U64>{e,2*part.shape[0],part.shape[1]};
                require(src->dtype==part.dtype&&src->shape==expected&&src->bytes==multiply(isDown?e:2*e,length,"Fused scale payload"),"Fused weight_scale mismatch");
                part.offset=src->offset+(isDown?U64(idx)*length:U64(idx)*2*length+(isUp?length:0));
            }else if(suffix=="weight_scale_2"||suffix=="input_scale"){
                const QString&tName=suffix=="weight_scale_2"?(isDown?outScale2:inScale2):(isDown?outInput:inInput);
                src=&map.constFind(tName).value();
                require(src->dtype==part.dtype,"Fused scalar scale dtype mismatch");
                if(isDown){
                    const bool ok=(src->shape==QVector<U64>{e}||src->shape==QVector<U64>{e,1})&&src->bytes==multiply(e,length,"Fused down scalar scale");
                    require(ok,"Fused down scalar scale shape mismatch");
                    part.offset=src->offset+U64(idx)*length;
                }else{
                    const bool pairShape=(src->shape==QVector<U64>{e,2}||src->shape==QVector<U64>{e,2,1})&&src->bytes==multiply(2*e,length,"Fused gate_up scalar scale");
                    require(pairShape,"Fused gate_up scalar scale shape mismatch (expected [E,2] or [E,2,1])");
                    part.offset=src->offset+U64(idx)*2*length+(isUp?length:0);
                }
            }else throw Error("Unexpected Granite role: "+part.role);
            part.storedName=src->name;
            part.shard=src->shard;
            part.shardName=shardLabel(*src);
            const U64 bound=shardBound(*src);
            require(part.offset<=bound&&part.size<=bound-part.offset,"Fused projection outside source file");
        }
        Q_UNUSED(qwenStyle);
        return parts;
    };
    if(all){all->reserve(b.count);for(int i=0;i<b.count;++i)all->append(resolve(i));return all->at(slot);}return resolve(slot);
}
