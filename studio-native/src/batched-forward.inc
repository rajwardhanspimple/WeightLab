// Advance all requested conditions one decoder layer at a time. Inputs and verified
// weights can be shared; attention, router decisions, expert outputs and state never are.
struct TrialProjectionPair{CoordinateExpert even,odd;};
QVector<QJsonObject> forwardArms(const ScoreSource&src,const QVector<int>&tokenIds,bool include,
                                 const Progress&pg,const QVector<TokenArm>&arms,const CanonicalStudyDonor*donor=nullptr,double fixedOffset=0,QJsonArray*interventions=nullptr,const TrialProjectionPair*foreign=nullptr,QJsonArray*mixtures=nullptr){
    bool projected=arms.contains(TokenArm::ProjectedEven)||arms.contains(TokenArm::ProjectedOdd);require(projected==bool(foreign)&&projected==bool(mixtures),"Foreign study requires distinct frozen sources and mixture receipt");
    if(foreign){require(arms==QVector<TokenArm>{TokenArm::Original,TokenArm::Identity,TokenArm::ProjectedEven,TokenArm::ProjectedOdd}&&!donor&&!interventions&&fixedOffset==0,"Mixed experimental conditions not supported");for(auto*w:{&foreign->even,&foreign->odd})require(w->dtype=="BF16"&&w->h==1024&&w->f==512&&w->gate.size()==1048576&&w->up.size()==1048576&&w->down.size()==1048576,"Invalid receiver-shaped maps");}
    require(tokenIds.size()>=2&&tokenIds.size()<=5&&!arms.isEmpty()&&arms.size()<=4,"Unsupported token or condition count");
    const int H=1024,F=512,E=32,T=tokenIds.size()-1,A=arms.size();const U64 plane=U64(H)*F*2;
    const auto embeddings=scoreTensor(src,"model.embed_tokens.weight",{49152,1024},pg);
    using Vector=QVector<double>;using Positions=QVector<Vector>;
    struct Branch{Positions states;QJsonArray trace;};
    QVector<Branch> branches(A);Positions initial;
    for(int t=0;t<T;t++){const auto row=unpackRouteBf(embeddings.mid(tokenIds[t]*H*2,H*2));Vector x;for(float q:row)x<<double(q)*12.;initial<<x;}
    for(auto&b:branches)b.states=initial;
    for(int layer=0;layer<24;layer++){
        const QString prefix=QString("model.layers.%1.").arg(layer);
        report(pg,QString("Forward decoder %1 / 24 · %2 condition(s)").arg(layer+1).arg(A),layer,24);
        auto get=[&](QString key,QVector<U64> shape){return unpackRouteBf(scoreTensor(src,prefix+key,shape,pg));};
        CausalPrefixWeights w;w.h=H;w.qHeads=16;w.kvHeads=8;w.theta=1500000.;w.eps=1e-6;w.attnScale=1./64;w.residualMultiplier=.22;
        w.normBefore=get("input_layernorm.weight",{1024});w.normAfter=get("post_attention_layernorm.weight",{1024});
        w.q=get("self_attn.q_proj.weight",{1024,1024});w.k=get("self_attn.k_proj.weight",{512,1024});
        w.v=get("self_attn.v_proj.weight",{512,1024});w.o=get("self_attn.o_proj.weight",{1024,1024});
        const auto gate=get("block_sparse_moe.router.layer.weight",{32,1024});
        const auto fused=scoreTensor(src,prefix+"block_sparse_moe.input_linear.weight",{32,1024,1024},pg);
        const auto down=scoreTensor(src,prefix+"block_sparse_moe.output_linear.weight",{32,1024,512},pg);
        QVector<CausalPrefixResult> causal;QVector<FullRoutes> routed;
        QVector<QVector<ForwardUse>>uses(foreign?36:34);
        QVector<QVector<Positions>> outputs(A,QVector<Positions>(T,Positions(8)));
        for(int a=0;a<A;a++){
            // Even equal identity conditions run the operators independently.
            const Progress armProgress=pg?Progress([&](const QString&stage,U64 n,U64 limit){return pg(QString("%1 · layer %2 · %3").arg(armName(arms[a])).arg(layer).arg(stage),n,limit);}):Progress{};
            causal<<causalPrefix(w,armProgress,branches[a].states);
            const bool adjust=layer==0&&arms[a]==TokenArm::InstructBiased;
            require(!adjust||interventions,"Missing intervention audit");
            routed<<fullRoutes(gate,causal[a].routerInput,E,8,adjust?fixedOffset:0,adjust?interventions:nullptr);
            if(foreign&&layer==0){if(a==0){for(int t=0;t<T;t++){const auto&slotsHere=routed[0].ids[t];const auto&weights=routed[0].weights[t];int k=slotsHere.indexOf(0);QJsonArray slotNames,masses;for(int i=0;i<8;i++){slotNames<<slotsHere[i];masses<<weights[i];}mixtures->append(QJsonObject{{"position",t},{"slots",slotNames},{"weights",masses},{"selected",k>=0},{"selectedRank",k<0?QJsonValue(QJsonValue::Null):QJsonValue(k+1)},{"selectedWeight",k<0?0.:weights[k]}});}}else require(routed[a].ids==routed[0].ids&&routed[a].weights==routed[0].weights,"Layer-zero receiver route changed before the expert");}
            scheduleForwardUses(uses,arms[a],a,layer,routed[a].ids);
        }
        for(int physical=0;physical<uses.size();physical++){
            if(uses[physical].isEmpty())continue;
            report(pg,QString("Layer %1 · evaluating selected expert computations").arg(layer),physical,uses.size());
            QByteArray inBytes,outBytes;
            if(physical==34||physical==35){require(foreign&&layer==0,"Invalid projected expert dispatch");const auto&w=physical==34?foreign->even:foreign->odd;inBytes=w.gate+w.up;outBytes=w.down;}
            else if(physical==32){require(donor,"Missing pinned experimental donor");inBytes=donor->input;outBytes=donor->down;}
            else{int e=physical==33?0:physical;inBytes=fused.mid(int(U64(e)*2*plane),int(2*plane));outBytes=down.mid(int(U64(e)*plane),int(plane));
                if(physical==33){inBytes=QByteArray(inBytes.constData(),inBytes.size());outBytes=QByteArray(outBytes.constData(),outBytes.size());}}
            const auto input=unpackRouteBf(inBytes),out=unpackRouteBf(outBytes);
            for(const auto&use:uses[physical]) outputs[use.a][use.t][use.k]=runFullExpert(input,out,causal[use.a].routerInput[use.t],F);
        }
        for(int a=0;a<A;a++){QJsonArray positions;for(int t=0;t<T;t++){
                QJsonArray picked;for(int id:routed[a].ids[t])picked<<id;double ss=0;auto&state=branches[a].states[t];const auto&row=outputs[a][t];
                for(int j=0;j<H;j++){double z=0;for(int k=0;k<8;k++)z+=routed[a].weights[t][k]*row[k][j];state[j]=causal[a].residual[t][j]+.22*z;ss+=state[j]*state[j];}
                positions<<QJsonObject{{"position",t},{"slots",picked},{"residualRMS",std::sqrt(ss/H)}};
            }branches[a].trace<<QJsonObject{{"layer",layer},{"positions",positions}};}
    }
    const auto gain=unpackRouteBf(scoreTensor(src,"model.norm.weight",{1024},pg));
    QVector<Positions> logits(A,Positions(T,Vector(49152)));
    for(auto&branch:branches)for(auto&state:branch.states){double sq=0;for(double z:state)sq+=z*z;double inv=1/std::sqrt(sq/H+1e-6);for(int j=0;j<H;j++)state[j]*=inv*gain[j];}
    for(int offset=0;offset<49152;offset+=128){report(pg,"Scoring complete tied vocabulary",offset,49152);const auto block=unpackRouteBf(embeddings.mid(offset*H*2,128*H*2));
        for(int a=0;a<A;a++)for(int t=0;t<T;t++){const auto&state=branches[a].states[t];auto&row=logits[a][t];
            for(int i=0;i<128;i++){const auto*coef=block.constData()+i*H;double z=0;for(int j=0;j<H;j++)z+=state[j]*coef[j];row[offset+i]=z/6.;}}}
    QJsonArray labelIds;for(int id:tokenIds)labelIds<<id;QVector<QJsonObject> result;
    for(int a=0;a<A;a++){QJsonArray scored;double total=0;for(int t=0;t<T;t++){auto o=scoreVocab(logits[a][t],tokenIds[t+1],include);o["position"]=t;o["inputId"]=tokenIds[t];total+=o["nll"].toDouble();scored<<o;}
        result<<QJsonObject{{"schema","weightlab.granite-token-score/1"},{"tokenIds",labelIds},{"baseIndexSHA256",routedIndexHash},{"baseShardSHA256",QJsonArray::fromStringList(src.shardHashes)},{"vocabulary",49152},{"decoderLayers",24},{"scoredTargets",T},{"sumNLL",total},{"meanNLL",total/T},{"scores",scored},{"layerTrace",branches[a].trace},{"scope","Original pinned Granite Base only. Teacher-forced probabilities for explicit caller IDs; 24 causal decoder layers, original BF16 coefficients and binary64 math, no training or weight edits, no generation or broad quality measurement."}};}
    return result;
}
