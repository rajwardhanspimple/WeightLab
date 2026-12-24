// Pinned shared layer adapters plus ONE isolated unit-mixing latent slot.
// In the actual model RMSNorm acts after routed expert aggregation. Unit mixing
// here is a stipulated counterfactual, not a linear contribution or a token route.
namespace {
constexpr U64 KimiAdapterBegin=14307344,KimiAdapterEnd=117074960;
constexpr auto KimiAdapterSHA="25d10cd5a2c279a8a9f079ca0125fcec2c74560aaa57c8452bc0be575d4a1d71";
struct KimiAdapterPlane{QString name,hash;QVector<U64> dims;U64 start=0;QByteArray bytes;};
struct KimiAdapters{QVector<KimiAdapterPlane> parts;QString sourceHash,indexHash,configHash,headerHash;};
KimiAdapters readPinnedKimiAdapters(const CatalogData&cat,const KimiMetadata&meta,const QString&path,const Progress&pg){
    require(cat.indexHash==kimiIndexPin()&&meta.text["latent_moe_use_norm"]==true&&meta.text["rms_norm_eps"].toDouble()==1e-5&&meta.text["hidden_size"]==7168&&meta.text["routed_expert_hidden_size"]==3584,"Unsupported pinned post-aggregation latent adapter contract");
    QFile f(path);require(f.open(QIODevice::ReadOnly)&&U64(f.size())==KimiAdapterEnd-KimiAdapterBegin,"Choose the exact local 102,767,616-byte adapter range, not the shard or six-plane expert capture");
    const QString prefix="language_model.model.layers.1.block_sparse_moe.routed_expert_";
    const QStringList names{"down_proj.weight","norm.weight","up_proj.weight"},expected{"630e60eec15d4760f1323987a90177f4e5e03b85570ddac61e3182a036eafcb6","fa90ca474be73004c05bef2f09c7da7f1ba4cdf5fcb37b568c0efe8d7cae805d","54ff8d1747e2bbe177b70a87647bd5e4046d47e6a9b11b942523c833125927cf"};
    const QVector<QVector<U64>> dims{{3584,7168},{3584},{7168,3584}};KimiAdapters out;out.indexHash=cat.indexHash;out.headerHash=meta.headerSHA;out.configHash=meta.configSHA;QCryptographicHash whole(QCryptographicHash::Sha256);U64 cursor=KimiAdapterBegin;
    for(int i=0;i<3;++i){KimiAdapterPlane p;p.name=prefix+names[i];p.dims=dims[i];const int id=cat.byName.value(p.name,-1);require(id>=0&&cat.shards.value(cat.entries[id].shard)=="model-00002-of-000096.safetensors","Pinned adapter is not on the verified source shard");
        const auto desc=meta.header[p.name].toObject();const auto range=desc["data_offsets"].toArray();require(desc["dtype"]=="BF16"&&shape(desc["shape"])==p.dims&&range.size()==2,"Unexpected BF16 adapter descriptor");
        p.start=integer(range[0],0,KimiAdapterEnd,"adapter start")+meta.headerSize+8;const U64 stop=integer(range[1],0,KimiAdapterEnd,"adapter end")+meta.headerSize+8,n=2*product(p.dims);
        require(p.start==cursor&&stop==cursor+n&&stop<=KimiAdapterEnd,"Unexpected or noncontiguous adapter geometry");
        p.bytes.reserve(int(n));QCryptographicHash plane(QCryptographicHash::Sha256);for(U64 at=0;at<n;){report(pg,"Authenticating shared "+names[i],at,n);auto bytes=exact(f,cursor-KimiAdapterBegin+at,qMin<U64>(MiB,n-at));plane.addData(bytes);whole.addData(bytes);p.bytes+=bytes;at+=U64(bytes.size());}
        p.hash=QString::fromLatin1(plane.result().toHex());require(p.hash==expected[i],"BF16 adapter plane differs from original publisher range");out.parts<<p;cursor=stop;
    }
    out.sourceHash=QString::fromLatin1(whole.result().toHex());require(cursor==KimiAdapterEnd&&out.sourceHash==KimiAdapterSHA&&U64(f.size())==KimiAdapterEnd-KimiAdapterBegin,"Adapter range digest/length disagrees with publisher");return out;
}
inline double kimiBF16Word(const uchar*p){const quint32 bits=quint32(qFromLittleEndian<quint16>(p))<<16;float x;std::memcpy(&x,&bits,4);return double(x);}
QVector<double> kimiAdapterProduct(const KimiAdapterPlane&p,const QVector<double>&x,const QString&phase,const Progress&pg){
    require(p.dims.size()==2&&p.dims[1]==U64(x.size())&&U64(p.bytes.size())==2*product(p.dims),"Adapter multiplication geometry mismatch");const int R=int(p.dims[0]),C=x.size();QVector<double> y(R);auto*b=reinterpret_cast<const uchar*>(p.bytes.constData());
    for(int i=0;i<R;++i){if(!(i&63))report(pg,phase,i,R);double sum=0.;const uchar*row=b+U64(i)*C*2;for(int j=0;j<C;++j)sum+=kimiBF16Word(row+2*j)*x[j];require(std::isfinite(sum),"Nonfinite BF16 adapter result");y[i]=sum;}report(pg,phase,R,R);return y;
}
std::pair<QVector<double>,QJsonObject> kimiPostMixNorm(const KimiAdapterPlane&p,const QVector<double>&y,double epsilon){
    require(p.dims==QVector<U64>{U64(y.size())}&&p.bytes.size()==2*y.size()&&!y.isEmpty()&&std::isfinite(epsilon)&&epsilon>0.,"Unexpected post-mixture norm shape");double squares=0.;for(double z:y){require(std::isfinite(z),"Nonfinite stipulated latent mixture");squares+=z*z;}const double mean=squares/y.size(),inv=1./std::sqrt(mean+epsilon);require(std::isfinite(mean)&&std::isfinite(inv),"Invalid post-mixture RMS");
    QVector<double> normalized(y.size());for(int j=0;j<y.size();++j){normalized[j]=y[j]*inv*kimiBF16Word(reinterpret_cast<const uchar*>(p.bytes.constData()+2*j));require(std::isfinite(normalized[j]),"Nonfinite post-mixture normalization");}
    return {normalized,{{"meanSquareBeforeNorm",mean},{"inverseRMS",inv},{"epsilon",epsilon}}};
}
}
QJsonObject probeKimiUnitResidual(const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const QString&inputs,const QString&expectedManifest,const Progress&pg){
    auto source=captureKimiCapsule(capsule,expectedManifest,pg);const auto a=[&]{auto cat=readCatalog(index,pg);auto meta=readKimiMetadata(cat,config,header);return readPinnedKimiAdapters(cat,meta,adapter,pg);}();
    require(source.region.indexDigest==a.indexHash&&source.region.configDigest==a.configHash&&source.region.headerDigest==a.headerHash,"Latent and layer adapter sources disagree");
    const int H=7168,L=3584,F=3072;QStringList labels;QVector<QVector<double>> vectors;QString inputHash;readProbeInputs(H,inputs,labels,vectors,inputHash);
    QJsonArray planes,rows;for(const auto&p:a.parts){QJsonArray sh;for(U64 n:p.dims)sh<<double(n);planes<<QJsonObject{{"name",p.name},{"dtype","BF16"},{"shape",sh},{"sourceBegin",QString::number(p.start)},{"sourceEndExclusive",QString::number(p.start+U64(p.bytes.size()))},{"sha256",p.hash}};}
    const auto&r=source.region;for(int n=0;n<vectors.size();++n){const QString phase=QString("Residual vector %1/%2").arg(n+1).arg(vectors.size());const auto&x=vectors[n];
        const auto latent=kimiAdapterProduct(a.parts[0],x,phase+" · shared down",pg);const auto g=kimiLatentMatvec(r.matrix[0],latent,phase+" · W1",pg),u=kimiLatentMatvec(r.matrix[2],latent,phase+" · W3",pg);
        QVector<double>ga(F),ub(F),mixed(F);for(int j=0;j<F;++j){double z=g[j],e=std::exp(-std::abs(z)),sigma=z>=0?1./(1.+e):e/(1.+e);ga[j]=4.*std::tanh(z/4.)*sigma;ub[j]=25.*std::tanh(u[j]/25.);mixed[j]=ga[j]*ub[j];}
        const auto isolated=kimiLatentMatvec(r.matrix[1],mixed,phase+" · W2 unit latent output",pg);const auto normalized=kimiPostMixNorm(a.parts[1],isolated,1e-5);const auto y=kimiAdapterProduct(a.parts[2],normalized.first,phase+" · shared up",pg);
        rows<<QJsonObject{{"label",labels[n]},{"input",kimiLatentStage(x)},{"downLatent",kimiLatentStage(latent)},{"gate",kimiLatentStage(g)},{"up",kimiLatentStage(u)},{"gateActivated",kimiLatentStage(ga)},{"upClipped",kimiLatentStage(ub)},{"mixed",kimiLatentStage(mixed)},{"latentExpertOutput",kimiLatentStage(isolated)},{"postUnitMixNorm",kimiLatentStage(normalized.first)},{"output",kimiLatentStage(y)},{"norm",normalized.second}};
    }
    return {{"schema","weightlab.kimi-unit-expert-residual/1"},{"sourceRevision","80aff651e9b2d2f5b9f70f92a0a7a77054418e16"},{"upstreamOperatorCommit","5e2296e447b9d076b231f87bc788b67ca693d271"},{"layer",1},{"slot",0},{"capsuleSHA256",source.fileSHA},{"capsuleManifestSHA256",source.model.manifestHash},{"expertRangeSHA256",r.sourceDigest},{"adapterRangeSHA256",a.sourceHash},{"adapterRangeBegin",QString::number(KimiAdapterBegin)},{"adapterRangeEndExclusive",QString::number(KimiAdapterEnd)},{"indexSHA256",a.indexHash},{"configSHA256",a.configHash},{"rawHeaderSHA256",a.headerHash},{"adapterPlanes",planes},{"externalResidualWidth",H},{"latentWidth",L},{"intermediateWidth",F},{"unitMixingWeight",1.},{"rmsNormEpsilon",1e-5},{"normalizationOrder","after unit latent expert output, before shared up projection"},{"accumulator","Scalar binary64 over original BF16 adapters and MXFP4 expert; not original quantized/FP32/BF16 kernel parity"},{"inputFileSHA256",inputs.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(inputHash)},{"inputKind",inputs.isEmpty()?"four fixed diagnostic vectors":"caller-supplied local residual vectors"},{"probes",rows},{"routerExecuted",false},{"otherExpertsExecuted",false},{"wholeShardVerified",false},{"checkpointVerified",false},{"canStage",false},{"training",false},{"inference",false},{"scope","Counterfactual isolated slot with fixed unit mixing on supplied residual coordinates. Actual RMSNorm sees routed mixture; individual normalized outputs are not additive. No real token routing, residual addition, shared-expert output, learned target map or quality claim."}};
}
QJsonObject verifyKimiResidualSyntheticMath(){
    // Exact manufactured BF16 rows and post-output RMS; no original payload involved.
    KimiAdapterPlane p;p.dims={2,2};p.bytes=QByteArray::fromHex("803f004000c0803f");auto x=kimiAdapterProduct(p,{2.,3.},"test",{});require(x==QVector<double>{8.,-1.},"BF16 orientation test failed");
    KimiAdapterPlane n;n.dims={2};n.bytes=QByteArray::fromHex("803f0040");auto z=kimiPostMixNorm(n,{3.,4.},1e-5);const double expected=1/std::sqrt(12.5+1e-5);require(z.first[0]==3.*expected&&z.first[1]==8.*expected,"Post-mixture RMS exact control failed");
    auto zero=kimiPostMixNorm(n,{0.,0.},1e-5);require(zero.first==QVector<double>{0.,0.},"Zero post-mixture RMS control failed");
    const QVector<double> input{2,3},gate{x[0],x[1]},up{x[1],x[0]};QVector<double>ga(2),ub(2),mixed(2);for(int i=0;i<2;++i){ga[i]=4*std::tanh(gate[i]/4)/(1+std::exp(-gate[i]));ub[i]=25*std::tanh(up[i]/25);mixed[i]=ga[i]*ub[i];}auto out=kimiAdapterProduct(p,mixed,"test",{});auto normalized=kimiPostMixNorm(n,out,1e-5);auto r=kimiAdapterProduct(p,normalized.first,"test",{});QJsonObject row{{"label","Manufactured unit-mix control"},{"input",kimiLatentStage(input)},{"downLatent",kimiLatentStage(x)},{"gate",kimiLatentStage(gate)},{"up",kimiLatentStage(up)},{"gateActivated",kimiLatentStage(ga)},{"upClipped",kimiLatentStage(ub)},{"mixed",kimiLatentStage(mixed)},{"latentExpertOutput",kimiLatentStage(out)},{"postUnitMixNorm",kimiLatentStage(normalized.first)},{"output",kimiLatentStage(r)},{"norm",normalized.second}};return{{"schema","weightlab.kimi-unit-expert-residual/1"},{"synthetic",true},{"externalResidualWidth",2},{"latentWidth",2},{"intermediateWidth",2},{"canStage",false},{"probes",QJsonArray{row}}};
}
