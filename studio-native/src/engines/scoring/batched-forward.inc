// Advance all requested conditions one decoder layer at a time. Inputs and verified
// weights can be shared; attention, router decisions, expert outputs and state never are.
using ForeignResponse=std::function<QVector<double>(const QVector<double>&,const Progress&)>;
struct TrialProjectionPair{CoordinateExpert even,odd;ForeignResponse prefixWrapper{},spreadWrapper{};};
QVector<QJsonObject> forwardGroups(const ScoreSource&src,const QVector<QVector<int>>&groups,bool include,
                                 const Progress&pg,const QVector<TokenArm>&arms,const CanonicalStudyDonor*donor=nullptr,double fixedOffset=0,QJsonArray*interventions=nullptr,const TrialProjectionPair*foreign=nullptr,QVector<QJsonArray>*mixtures=nullptr,QVector<QJsonArray>*uniformPolicyEvidence=nullptr){
    const bool sharedOffset=uniformPolicyEvidence!=nullptr;require(!sharedOffset||(foreign&&!donor&&!interventions&&std::isfinite(fixedOffset)&&std::abs(fixedOffset)<=8),"Uniform router comparison requires pinned foreign pair and bounded finite score offset");
    const bool wrapper=arms.contains(TokenArm::WrapperPrefix)||arms.contains(TokenArm::WrapperSpread);bool projected=wrapper||arms.contains(TokenArm::ProjectedEven)||arms.contains(TokenArm::ProjectedOdd);require(projected==bool(foreign)&&projected==bool(mixtures),"Foreign study requires distinct frozen sources and mixture receipt");
    if(foreign){require(wrapper==bool(foreign->prefixWrapper)&&wrapper==bool(foreign->spreadWrapper) ,"Unsupported external wrapper or router policy");const QVector<TokenArm> wanted=wrapper?(sharedOffset?QVector<TokenArm>{TokenArm::Original,TokenArm::WrapperPrefix,TokenArm::WrapperSpread}:QVector<TokenArm>{TokenArm::Original,TokenArm::Identity,TokenArm::WrapperPrefix,TokenArm::WrapperSpread}):sharedOffset?QVector<TokenArm>{TokenArm::Original,TokenArm::ProjectedEven,TokenArm::ProjectedOdd}:QVector<TokenArm>{TokenArm::Original,TokenArm::Identity,TokenArm::ProjectedEven,TokenArm::ProjectedOdd};require(arms==wanted&&!donor&&!interventions&&(sharedOffset||fixedOffset==0),"Unsupported foreign experiment arms or policy");if(!wrapper)for(auto*w:{&foreign->even,&foreign->odd})require(w->dtype=="BF16"&&w->h==1024&&w->f==512&&w->gate.size()==1048576&&w->up.size()==1048576&&w->down.size()==1048576,"Invalid receiver-shaped maps");}
    require(!groups.isEmpty()&&groups.size()<=4&&(groups.size()==1||foreign)&&!arms.isEmpty()&&arms.size()<=4,"Unsupported independent group or condition count");
    const int H=1024,F=512,E=32,T=groups[0].size()-1,C=arms.size(),A=C*groups.size();require(T>=1&&T<=4,"Unsupported per-context length");
    for(const auto&g:groups){require(g.size()==T+1,"Independent batch contexts must have equal length");for(int id:g)require(id>=0&&id<49152,"Invalid batch vocabulary ID");}
    if(mixtures)*mixtures=QVector<QJsonArray>(groups.size());
    if(sharedOffset)*uniformPolicyEvidence=QVector<QJsonArray>(groups.size());
    const U64 plane=U64(H)*F*2;
    const auto embeddings=scoreTensor(src,"model.embed_tokens.weight",{49152,1024},pg);
    using Vector=QVector<double>;using Positions=QVector<Vector>;
    struct Branch{Positions states;QJsonArray trace;};
    QVector<Branch> branches(A);
    for(int g=0;g<groups.size();g++){Positions initial;for(int t=0;t<T;t++){const auto row=unpackRouteBf(embeddings.mid(groups[g][t]*H*2,H*2));Vector x;for(float q:row)x<<double(q)*12.;initial<<x;}
        for(int i=0;i<C;i++)branches[g*C+i].states=initial;}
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
            const Progress armProgress=pg?Progress([&](const QString&stage,U64 n,U64 limit){return pg(QString("%1 · layer %2 · %3").arg(armName(arms[a%C])).arg(layer).arg(stage),n,limit);}):Progress{};
            causal<<causalPrefix(w,armProgress,branches[a].states);
            const bool adjust=layer==0&&(sharedOffset||arms[a%C]==TokenArm::InstructBiased);QJsonArray ownPolicy;
            require(!adjust||interventions||sharedOffset,"Missing intervention audit");
            routed<<fullRoutes(gate,causal[a].routerInput,E,8,adjust?fixedOffset:0,adjust?(sharedOffset?&ownPolicy:interventions):nullptr);
            if(layer==0&&sharedOffset){const int g=a/C;if(a%C==0)(*uniformPolicyEvidence)[g]=ownPolicy;else require((*uniformPolicyEvidence)[g]==ownPolicy,"Raw router evidence differs before substitution under a common policy");}
            if(foreign&&layer==0){int group=a/C,original=group*C;if(a==original){for(int t=0;t<T;t++){const auto&slotsHere=routed[original].ids[t];const auto&weights=routed[original].weights[t];int k=slotsHere.indexOf(0);QJsonArray slotNames,masses;for(int i=0;i<8;i++){slotNames<<slotsHere[i];masses<<weights[i];}(*mixtures)[group].append(QJsonObject{{"position",t},{"slots",slotNames},{"weights",masses},{"selected",k>=0},{"selectedRank",k<0?QJsonValue(QJsonValue::Null):QJsonValue(k+1)},{"selectedWeight",k<0?0.:weights[k]}});}}else require(routed[a].ids==routed[original].ids&&routed[a].weights==routed[original].weights,"Layer-zero receiver route changed before the expert");}
            scheduleForwardUses(uses,arms[a%C],a,layer,routed[a].ids,A);
        }
        for(int physical=0;physical<uses.size();physical++){
            if(uses[physical].isEmpty())continue;
            report(pg,QString("Layer %1 · evaluating selected expert computations").arg(layer),physical,uses.size());
            if(wrapper&&(physical==34||physical==35)){require(foreign&&layer==0,"Invalid isolated wrapper dispatch");const auto&op=physical==34?foreign->prefixWrapper:foreign->spreadWrapper;for(const auto&use:uses[physical]){auto v=op(causal[use.a].routerInput[use.t],pg);require(v.size()==H&&std::all_of(v.cbegin(),v.cend(),[](double z){return std::isfinite(z);}),"Invalid whole wrapper output");outputs[use.a][use.t][use.k]=std::move(v);}continue;}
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
    QVector<QJsonObject> result;
    for(int a=0;a<A;a++){const auto&tokenIds=groups[a/C];QJsonArray labelIds;for(int id:tokenIds)labelIds<<id;QJsonArray scored;double total=0;for(int t=0;t<T;t++){auto o=scoreVocab(logits[a][t],tokenIds[t+1],include);o["position"]=t;o["inputId"]=tokenIds[t];total+=o["nll"].toDouble();scored<<o;}
        result<<QJsonObject{{"schema","weightlab.granite-token-score/1"},{"tokenIds",labelIds},{"baseIndexSHA256",routedIndexHash},{"baseShardSHA256",QJsonArray::fromStringList(src.shardHashes)},{"vocabulary",49152},{"decoderLayers",24},{"scoredTargets",T},{"sumNLL",total},{"meanNLL",total/T},{"scores",scored},{"layerTrace",branches[a].trace},{"scope","Original pinned Granite Base only. Teacher-forced probabilities for explicit caller IDs; 24 causal decoder layers, original BF16 coefficients and binary64 math, no training or weight edits, no generation or broad quality measurement."}};}
    return result;
}

QVector<QJsonObject> forwardArms(const ScoreSource&src,const QVector<int>&ids,bool include,const Progress&pg,const QVector<TokenArm>&arms,const CanonicalStudyDonor*donor=nullptr,double fixedOffset=0,QJsonArray*interventions=nullptr,const TrialProjectionPair*foreign=nullptr,QJsonArray*mixtures=nullptr){
    QVector<QJsonArray> per;auto r=forwardGroups(src,{ids},include,pg,arms,donor,fixedOffset,interventions,foreign,mixtures?&per:nullptr);
    if(mixtures){require(per.size()==1,"Missing original receiver mixture");*mixtures=per[0];}return r;
}
