namespace {
void readProbeInputs(int H,const QString&inputs,QStringList&labels,QVector<QVector<double>>&xs,QString&inputHash){
    if(inputs.isEmpty()){labels=QStringList{"Zero control","First coordinate","Last coordinate","Centered periodic"};xs=QVector<QVector<double>>(4,QVector<double>(H,0.));xs[1][0]=1;xs[2][H-1]=1;for(int j=0;j<H;++j)xs[3][j]=double(((j*7+3)%17)-8)/8;}
    else{QFile in(inputs);require(in.open(QIODevice::ReadOnly)&&in.size()>0&&in.size()<=qint64(MiB),"Probe JSON missing or exceeds 1 MiB");auto raw=in.readAll();inputHash=digest(raw);auto data=object(raw);fields(data,{"schema","vectors"});auto rows=data["vectors"].toArray();
        require(data["schema"]=="weightlab.probes/1"&&rows.size()>=1&&rows.size()<=8,"Expected one to eight weightlab.probes/1 vectors");for(const auto&v:rows){auto o=v.toObject();fields(o,{"label","values"});auto n=o["label"].toString();require(!n.trimmed().isEmpty()&&n.size()<=100&&!labels.contains(n),"Invalid or duplicate vector label");auto a=o["values"].toArray();require(a.size()==H,"Wrong probe hidden width");QVector<double>x;
            for(const auto&element:a){double z=element.toDouble(std::numeric_limits<double>::quiet_NaN());require(std::isfinite(z)&&std::abs(z)<=1e6,"Probe values must be finite, magnitude ≤1,000,000");x<<z;}labels<<n;xs<<x;}}
}
}
namespace {
struct FloatCapsule{Model m;Binding binding;QMap<QString,QVector<double>> weights;};
FloatCapsule captureFloatCapsule(const QString&path,const QString&expected,const Progress&pg){
    QFile f(path);require(f.open(QIODevice::ReadOnly)&&f.size()>=65&&U64(f.size())<=64*MiB,"Float expert analysis requires a MOEX no larger than 64 MiB");
    require(exact(f,0,4)=="MOEX","Expected a local verified MOEX");auto m=readModelOpen(f,path,pg);
    require(m.verifiedArchive&&(expected.isEmpty()||expected==m.manifestHash),"Selected MOEX identity changed; reopen");
    auto b=parseBinding(m.archiveManifest["source"].toObject());int H=b.hidden,F=b.intermediate;
    require((b.precision=="F32"||b.precision=="BF16"||b.precision=="F16")&&m.tensors.size()==3,"Only F32, BF16 and F16 bias-free SwiGLU projections are supported");
    require(H>0&&F>0&&H<=4096&&F<=4096&&U64(H)*U64(F)<=2097152,"Float analysis limit: 4,096 coordinates per axis and 2,097,152 coefficients per projection");
    QMap<QString,QVector<double>> weights;const auto chunks=m.archiveManifest["chunks"].toArray();
    for(int i=0;i<m.tensors.size();++i){const auto&t=m.tensors[i];bool down=t.name=="down.weight";require((down||t.name=="up.weight"||t.name=="gate.weight")&&!weights.contains(t.name)&&t.shape==QVector<U64>{U64(down?H:F),U64(down?F:H)}&&t.dtype==b.precision,"Unsupported projection");
        auto raw=exact(f,t.offset,t.bytes);require(digest(raw)==chunks[i].toObject()["sha256"].toString(),"Projection changed since validation");auto&w=weights[t.name];w.resize(int(t.elements));
        for(int j=0;j<w.size();++j){if(!(j&65535))report(pg,"Decoding "+t.name,j,w.size());w[j]=decode(reinterpret_cast<const uchar*>(raw.constData()+j*t.unitBytes),t.dtype);require(std::isfinite(w[j]),"Non-finite coefficients");}}
    require(hashSegment(f,0,m.headerBytes,nullptr,nullptr,pg,"Rechecking archive header")==m.headerHash&&U64(f.size())==m.fileBytes,"MOEX header changed");
    return {std::move(m),std::move(b),std::move(weights)};
}
}
QJsonObject probeExpert(const QString&path,const QString&inputs,const QString&expected,const Progress&pg){
    const auto snapshot=captureFloatCapsule(path,expected,pg);const auto&m=snapshot.m;const auto&b=snapshot.binding;const auto&weights=snapshot.weights;const int H=b.hidden,F=b.intermediate;QStringList labels;QVector<QVector<double>> xs;QString inputHash;readProbeInputs(H,inputs,labels,xs,inputHash);
    const auto&gate=weights.constFind("gate.weight").value();const auto&up=weights.constFind("up.weight").value();const auto&down=weights.constFind("down.weight").value();
    auto stats=[](const QVector<double>&v){double sum=0,peak=0;for(double z:v){require(std::isfinite(z),"Non-finite response");sum+=z*z;peak=qMax(peak,std::abs(z));}require(std::isfinite(sum),"Response exceeds RMS budget");return QJsonObject{{"rms",std::sqrt(sum/v.size())},{"maxAbs",peak}};};
    QJsonArray results;for(int k=0;k<xs.size();++k){const auto&x=xs[k];QVector<double>g(F),u(F),mixed(F),y(H);QJsonArray coordinates;
        for(int i=0;i<F;++i){if(!(i&127))report(pg,"Gate and up · "+labels[k],i,F);double a=0,c=0;int row=i*H;for(int j=0;j<H;++j){a+=gate[row+j]*x[j];c+=up[row+j]*x[j];}g[i]=a;u[i]=c;double e=std::exp(-std::abs(a));mixed[i]=(a>=0?a/(1+e):a*e/(1+e))*c;}
        for(int j=0;j<H;++j){if(!(j&127))report(pg,"Down · "+labels[k],j,H);double z=0;for(int i=0;i<F;++i)z+=down[j*F+i]*mixed[i];y[j]=z;coordinates<<z;}
        results.append(QJsonObject{{"label",labels[k]},{"input",stats(x)},{"gate",stats(g)},{"up",stats(u)},{"siluTimesUp",stats(mixed)},{"output",stats(y)},{"outputCoordinates",coordinates}});}
    return {{"schema","weightlab.isolated-expert-probes/1"},{"archiveManifestSHA256",m.manifestHash},{"declaredSourceSHA256",b.sha},{"layer",b.layer},{"slot",m.archiveManifest["slot"]},{"hidden",H},{"intermediate",F},{"precision",b.precision},{"accumulator","IEEE binary64 scalar, row-major [output,input]"},{"inputKind",inputs.isEmpty()?"four fixed diagnostic vectors":"caller-supplied local vectors"},{"inputFileSHA256",inputs.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(inputHash)},{"probes",results},{"scope","Isolated expert only: no router, embeddings, residuals, whole-model inference, training or quality verdict."}};
}
