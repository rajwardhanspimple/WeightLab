// Read-only mathematical probe of the verified six-plane MXFP4 range.
// Never substitute SwiGLU for SiTU or interpret a latent coordinate as a residual coordinate.
namespace {
QVector<double> kimiLatentMatvec(const KimiStoredMatrix&m,const QVector<double>&x,const QString&phase,const Progress&pg){
    require(m.cols==x.size()&&m.rows>0&&m.cols>0&&m.cols%32==0&&m.packed.size()==qint64(m.rows)*m.cols/2&&m.scales.size()==qint64(m.rows)*m.cols/32,"Invalid packed matrix geometry");
    constexpr double levels[]{0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.};
    QVector<double> y(m.rows);const uchar*bytes=reinterpret_cast<const uchar*>(m.packed.constData()),*scales=reinterpret_cast<const uchar*>(m.scales.constData());const int ng=m.cols/32;
    for(int row=0;row<m.rows;++row){
        if(!(row&63))report(pg,phase,row,m.rows);
        double sum=0.;
        for(int group=0;group<ng;++group){const int block=row*ng+group,exp=scales[block];require(exp!=255,"Unavailable MXFP4 exponent: latent computation refused");
            const double scale=std::ldexp(1.,exp-127);const uchar*p=bytes+16*block;const double*z=x.constData()+32*group;
            for(int c=0;c<16;++c){const int b=p[c];sum+=(levels[b&15]*scale)*z[c*2];sum+=(levels[b>>4]*scale)*z[c*2+1];}
        }
        require(std::isfinite(sum),"Non-finite latent projection");y[row]=sum;
    }report(pg,phase,m.rows,m.rows);return y;
}
QJsonObject kimiLatentStage(const QVector<double>&v){
    double peak=0.,sum=0.;QJsonArray values;for(double z:v){require(std::isfinite(z),"Non-finite latent stage");peak=qMax(peak,std::abs(z));sum+=z*z;values<<z;}require(!v.isEmpty()&&std::isfinite(sum),"Latent stage outside numeric envelope");return{{"coordinates",values},{"rms",std::sqrt(sum/v.size())},{"maxAbs",peak},{"width",v.size()}};
}
QJsonObject kimiLatentEvaluate(const KimiRegion&r,const QString&file,bool synthetic,const Progress&pg){
    require(r.matrix.size()==3,"Three complete matrices required");const int H=r.matrix[0].cols,F=r.matrix[0].rows;
    require(H>0&&H<=3584&&F>0&&F<=3072&&r.matrix[0].name=="w1"&&r.matrix[1].name=="w2"&&r.matrix[2].name=="w3"&&r.matrix[2].rows==F&&r.matrix[2].cols==H&&r.matrix[1].rows==H&&r.matrix[1].cols==F,"Unsupported SiTU plane geometry/order");
    QStringList names;QVector<QVector<double>> vectors;QString inputHash;readProbeInputs(H,file,names,vectors,inputHash);
    QJsonArray probes,matrixMetadata;
    for(const auto&m:r.matrix)matrixMetadata<<QJsonObject{{"matrix",m.name},{"role",m.name=="w1"?"gate":m.name=="w2"?"down":"up"},{"shape",QJsonArray{m.rows,m.cols}},{"packedSHA256",m.packedHash},{"scaleSHA256",m.scaleHash},{"packedStart",QString::number(m.packedStart)},{"scaleStart",QString::number(m.scaleStart)}};
    for(int n=0;n<vectors.size();++n){
        const auto&x=vectors[n];const auto prefix=QString("Vector %1 of %2").arg(n+1).arg(vectors.size());
        auto gate=kimiLatentMatvec(r.matrix[0],x,prefix+" · W1 gate",pg),up=kimiLatentMatvec(r.matrix[2],x,prefix+" · W3 up",pg);
        QVector<double>a(F),b(F),mixed(F);for(int i=0;i<F;++i){
            const double g=gate[i],u=up[i],e=std::exp(-std::abs(g));const double sigmoid=g>=0?1./(1.+e):e/(1.+e);
            a[i]=4.*std::tanh(g/4.)*sigmoid;b[i]=25.*std::tanh(u/25.);mixed[i]=a[i]*b[i];
        }
        auto y=kimiLatentMatvec(r.matrix[1],mixed,prefix+" · W2 down",pg);
        probes<<QJsonObject{{"label",names[n]},{"input",kimiLatentStage(x)},{"gate",kimiLatentStage(gate)},{"up",kimiLatentStage(up)},{"gateActivated",kimiLatentStage(a)},{"upClipped",kimiLatentStage(b)},{"mixed",kimiLatentStage(mixed)},{"output",kimiLatentStage(y)}};
    }
    return {{"schema","weightlab.kimi-latent-situ/1"},{"synthetic",synthetic},{"sourceRevision",synthetic?QJsonValue(QJsonValue::Null):QJsonValue("80aff651e9b2d2f5b9f70f92a0a7a77054418e16")},{"operatorSourceCommit","5e2296e447b9d076b231f87bc788b67ca693d271"},{"regionSHA256",r.sourceDigest},{"indexSHA256",r.indexDigest},{"configSHA256",r.configDigest},{"rawHeaderSHA256",r.headerDigest},{"sourceShard","model-00002-of-000096.safetensors"},{"regionBegin",synthetic?QJsonValue(QJsonValue::Null):QJsonValue("1268562960")},{"regionEndExclusive",synthetic?QJsonValue(QJsonValue::Null):QJsonValue("1286110224")},{"wholeShardVerified",false},{"checkpointVerified",false},{"layer",1},{"slot",0},{"latentWidth",H},{"intermediateWidth",F},{"externalResidualWidth",synthetic?QJsonValue(QJsonValue::Null):QJsonValue(7168)},{"gateBeta",4.},{"upBeta",25.},{"format","MXFP4 E2M1 low nibble first / E8M0 group32"},{"equation","W2((4*tanh((W1*x)/4)*sigmoid(W1*x))*(25*tanh((W3*x)/25)))"},{"accumulator","Binary64 scalar, stored output-major rows, no original quantized-kernel parity claim"},{"inputKind",file.isEmpty()?"four fixed diagnostic vectors":"caller-supplied local vectors"},{"inputFileSHA256",file.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(inputHash)},{"planes",matrixMetadata},{"probes",probes},{"canStage",false},{"inference",false},{"training",false},{"scope","One isolated mathematical latent expert on supplied coordinates. Missing latent adapters/norms, router, original kernel rounding, basis correspondence, whole-model quality and target writes."}};
}
}
QJsonObject probeKimiLatent(const KimiRegion&r,const QString&file,const Progress&pg){
    require(r.sourceDigest==KimiRegionID&&r.matrix.size()==3&&r.matrix[0].rows==3072&&r.matrix[0].cols==3584&&r.indexDigest==kimiIndexPin()&&r.configDigest=="d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"&&r.headerDigest=="b91d17c110908e42f20e36949c0267fa43248364201a81a6db57dace3bf29776","Only the authenticated original Kimi L1/E0 range is supported");
    // Rebind the complete in-memory payload to the verified original range before computing.
    QCryptographicHash hash(QCryptographicHash::Sha256);for(const auto&m:r.matrix){require(digest(m.packed)==m.packedHash&&digest(m.scales)==m.scaleHash,"Kimi plane changed after verification");hash.addData(m.packed);hash.addData(m.scales);}require(QString::fromLatin1(hash.result().toHex())==KimiRegionID,"Kimi source interval changed");
    return kimiLatentEvaluate(r,file,false,pg);
}
QJsonObject kimiLatentSyntheticControl(){
    KimiRegion r;r.sourceDigest="SYNTHETIC-QA";
    for(int k=0;k<3;++k){KimiStoredMatrix m;m.name=QString("w%1").arg(k+1);m.rows=m.cols=32;m.packed.fill(0,512);m.scales.fill(char(127),32);
        // Only output row 0, input col 0. Gate=2*x0, up=-3*x0, down=4*mixed0.
        m.packed[0]=char(k==0?4:k==1?6:13);r.matrix<<m;
    }
    auto out=kimiLatentEvaluate(r,{},true,{});auto rows=out["probes"].toArray();double z=rows[1].toObject()["output"].toObject()["coordinates"].toArray()[0].toDouble();
    require(std::abs(z-(4.*(4.*std::tanh(.5)/(1.+std::exp(-2.)))*(25.*std::tanh(-3./25.))))<1e-12,"SiTU reference scalar mismatch");
    for(auto i:{0,2})for(auto value:rows[i].toObject()["output"].toObject()["coordinates"].toArray())require(value.toDouble()==0.,"Zero-control mismatch");
    r.matrix[0].scales[31]=char(255);bool refused=false;try{(void)kimiLatentEvaluate(r,{},true,{});}catch(const std::exception&){refused=true;}require(refused,"Unavailable scale did not fail the full probe");return out;
}
