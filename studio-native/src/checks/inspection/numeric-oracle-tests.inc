// Independent reference deliberately uses value-space exponent arithmetic,
// not the product converter's bit shifts. Everything here is synthetic.
namespace numerical_oracle {
quint32 rounded(double x){const auto n=quint32(std::floor(x));const double d=x-double(n);return n+(d>.5||(d==.5&&(n%2)));}
QByteArray encode(double x,QString type){
    if(type=="F32"){float f=float(x);quint32 u;std::memcpy(&u,&f,4);QByteArray out(4,0);qToLittleEndian(u,reinterpret_cast<uchar*>(out.data()));return out;}
    const bool bf=type=="BF16";const int mant=bf?7:10,bias=bf?127:15,expMax=2*bias+1;
    const double ax=std::abs(x);int field=0;
    if(ax>0){int e=0;std::frexp(ax,&e);--e;const int unit=1<<mant;
        if(e<1-bias)field=int(rounded(std::ldexp(ax,bias-1+mant)));
        else if(e>bias)field=expMax*unit;
        else{const int sig=int(rounded(std::ldexp(ax,mant-e)));field=(e+bias-1)*unit+sig;}}
    quint16 word=quint16(field)|(std::signbit(x)?0x8000:0);QByteArray bytes(2,0);
    qToLittleEndian(word,reinterpret_cast<uchar*>(bytes.data()));return bytes;
}
double decodeValue(const QByteArray&bytes,const QString&type){
    auto*p=reinterpret_cast<const uchar*>(bytes.constData());
    if(type=="F32"){quint32 u=qFromLittleEndian<quint32>(p);float f;std::memcpy(&f,&u,4);return f;}
    const int w=qFromLittleEndian<quint16>(p),m=type=="BF16"?7:10,b=type=="BF16"?127:15;
    const int exp=(w&32767)>>m,frac=w&((1<<m)-1);
    double v=exp==2*b+1?INFINITY:exp?std::ldexp(double((1<<m)+frac),exp-b-m):std::ldexp(double(frac),1-b-m);
    return (w>>15)?-v:v;
}
struct Synthetic{Binding b;QString path;QByteArray file;QVector<QPair<int,int>> dst;QVector<QByteArray> donor;};
Synthetic make(const QString&path,const Binding&original,const QString&from,const QString&to,const QString&parent,bool overflow=false,bool wrongWitness=false){
    QVector<double> vals{0.,-0.,1.,-1.,1.00390625,1.01171875,1.00048828125,1.00146484375,std::ldexp(1.,-24),std::ldexp(1.,-25),
                          std::ldexp(3.,-25),std::ldexp(1.,-126),std::ldexp(1.,-133),-2.75,319.125};
    if(overflow)vals[4]=70000.;
    QJsonObject json,md;QByteArray data;Synthetic result;auto b=original;
    b.precision=to;b.source["precision"]=to;b.source["checkpoint"]="weightlab/native-rounding-control";b.source["revision"]="finite-rne-v1";
    if(!parent.isEmpty()){md["weightlab_parent_sha256"]=parent;json["__metadata__"]=md;}
    auto tensor=[&](const QString&name,QString dtype,QJsonArray dims,const QByteArray&payload){
        const int off=data.size();json[name]=QJsonObject{{"dtype",dtype},{"shape",dims},{"data_offsets",QJsonArray{off,off+payload.size()}}};data+=payload;return off;};
    QByteArray router;for(int i=0;i<36;++i)router+=encode((i-14)/8.,"F32");
    tensor("model.layers.0.mlp.gate.weight","F32",QJsonArray{6,6},router);
    for(int slot=0;slot<6;++slot)for(int role=0;role<3;++role){
        QByteArray blob;for(int j=0;j<48;++j){
            double x=slot==0?vals[(j+role)%vals.size()]:double(slot)+j/32.;
            const double archived=decodeValue(encode(x,from),from);
            auto enc=encode(archived,to);if(wrongWitness&&slot==0&&j==3&&role==1)enc=encode(5.,to);blob+=enc;}
        const QStringList names{"gate","up","down"};
        const int off=tensor(QString("model.layers.0.mlp.experts.%1.%2_proj.weight").arg(slot).arg(names[role]),to,role==2?QJsonArray{6,8}:QJsonArray{8,6},blob);
        if(slot==0)result.donor.append(blob);
        if(slot==2)result.dst.append({off,blob.size()});
    }
    const auto h=QJsonDocument(json).toJson(QJsonDocument::Compact);QByteArray prefix(8,0);
    qToLittleEndian<quint64>(h.size(),reinterpret_cast<uchar*>(prefix.data()));result.file=prefix+h+data;
    for(auto&dst:result.dst)dst.first+=8+h.size();
    putNew(path,result.file);b.sha=hashFile(path);b.source["sha256"]=b.sha;result.b=b;result.path=path;return result;
}
}
void verifyNumericMatrix(const QDir&fd,const QString&tmp){
    using namespace numerical_oracle;
    const auto b=readBinding(fd.filePath("small.binding.json"));QDir d(tmp);
    for(const QString&from:QStringList{"F32","F16","BF16"}){
        auto src=make(d.filePath("reference-"+from+".safetensors"),b,from,from,{});
        const auto arch=d.filePath("reference-"+from+".moex");exportExpertMoex(loadModel(src.path),src.b,0,arch);
        for(const QString&to:QStringList{"F32","F16","BF16"})if(from!=to){
            const auto prefix=from+"-"+to;auto target=make(d.filePath(prefix+".safetensors"),b,from,to,src.b.sha);
            const auto plan=transferExpert(arch,target.path,target.b,2);assertTest(plan.allowed&&plan.verdict=="Witnessed numeric conversion","independent mixed-precision plan "+prefix);
            const auto out=d.filePath("converted-"+prefix+".safetensors");
            auto receipt=transferExpert(arch,target.path,target.b,2,out,plan.manifest);
            QByteArray expected=target.file;for(int i=0;i<3;++i)expected.replace(target.dst[i].first,target.dst[i].second,target.donor[i]);
            assertTest(readBytes(out)==expected&&receipt.outputSha==hashFile(out)&&readBytes(target.path)==target.file,"full independently encoded conversion output "+prefix);
        }
    }
    auto src=make(d.filePath("rounding-overflow-src.safetensors"),b,"F32","F32",{},true);auto arch=d.filePath("overflow.moex");
    exportExpertMoex(loadModel(src.path),src.b,0,arch);
    auto dest=make(d.filePath("rounding-overflow-dst.safetensors"),b,"F32","F16",src.b.sha,true);auto denied=transferExpert(arch,dest.path,dest.b,2);
    assertTest(!denied.allowed&&denied.reason.contains("overflows"),"finite 70000 into F16 refuses instead of saturation");
    auto good=make(d.filePath("wrong-conversion-source.safetensors"),b,"F32","F32",{});auto ga=d.filePath("wrong-conversion.moex");
    exportExpertMoex(loadModel(good.path),good.b,0,ga);auto wrong=make(d.filePath("wrong-numeric-witness.safetensors"),b,"F32","BF16",good.b.sha,false,true);
    auto bad=transferExpert(ga,wrong.path,wrong.b,2);assertTest(!bad.allowed&&bad.reason.contains("source slot"),"metadata cannot authorize mismatched converted source bytes");
}
