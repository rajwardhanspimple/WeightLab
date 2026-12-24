namespace width_oracle{
struct File{QString path;Binding b;QByteArray bytes;QVector<QPair<int,int>> dest;QVector<QByteArray>donor;};
double coeff(int role,int ch,int h,int slot,bool inert,bool tiny){
    if(slot==0&&inert&&((role==0&&ch==1)||(role==1&&ch==3)||(role==2&&ch==6)))
        return tiny?std::ldexp(1.,-90):(h%2?-0.:0.);
    return ((ch*7+h*3+role*5+slot*2)%23+1)*((h+ch+role)%2?-1.:1.)/32.;
}
File make(const QString&path,const Binding&orig,const QString&dtype,const QVector<int>&map,
          const QString&parent,bool inert,bool tiny=false,bool falseWitness=false,const std::function<double(int,int,int,int)>&custom={}){
    File f;f.path=path;f.b=orig;f.b.intermediate=map.size();f.b.precision=dtype;
    f.b.source["checkpoint"]="weightlab/neutral-width-oracle";f.b.source["revision"]="axis-controls-v1";
    f.b.source["intermediate"]=map.size();f.b.source["precision"]=dtype;
    QJsonObject hdr;if(!parent.isEmpty())hdr["__metadata__"]=QJsonObject{{"weightlab_parent_sha256",parent}};
    QByteArray payload;auto add=[&](QString name,QString dt,QJsonArray shape,QByteArray data){
        int off=payload.size();hdr[name]=QJsonObject{{"dtype",dt},{"shape",shape},{"data_offsets",QJsonArray{off,off+data.size()}}};payload+=data;return off;};
    QByteArray router;for(int i=0;i<36;++i)router+=numerical_oracle::encode((i-15)/8.,"F32");
    add("model.layers.0.mlp.gate.weight","F32",QJsonArray{6,6},router);int w=map.size(),d=6;
    for(int slot=0;slot<6;++slot)for(int role=0;role<3;++role){
        QByteArray data;int rows=role==2?d:w,cols=role==2?w:d;
        for(int r=0;r<rows;++r)for(int c=0;c<cols;++c){int channel=role==2?c:r,h=role==2?r:c;
            int source=map[channel];double value=slot==0&&source<0?0.:coeff(role,slot==0?source:channel,h,slot,inert,tiny);
            if(custom)value=custom(role,slot==0?source:channel,h,slot);
            if(falseWitness&&slot==0&&role==0&&r==0&&c==0)value=.8125;
            data+=numerical_oracle::encode(value,dtype);}
        QStringList names{"gate","up","down"};int off=add(QString("model.layers.0.mlp.experts.%1.%2_proj.weight").arg(slot).arg(names[role]),dtype,{rows,cols},data);
        if(slot==0)f.donor<<data;
        if(slot==2)f.dest.append({off,data.size()});
    }
    QByteArray h=QJsonDocument(hdr).toJson(QJsonDocument::Compact),len(8,0);qToLittleEndian<quint64>(h.size(),reinterpret_cast<uchar*>(len.data()));
    f.bytes=len+h+payload;for(auto&d:f.dest)d.first+=8+h.size();putNew(f.path,f.bytes);f.b.sha=hashFile(f.path);f.b.source["sha256"]=f.b.sha;return f;
}
// Value-space evaluation of the actual decoded tensors, not the index list or copy plan.
QVector<double> expert(const QString&file,int slot,const QVector<double>&x){
    const auto raw=readBytes(file);const auto m=loadModel(file);QVector<QVector<double>> value(3);
    QStringList names{"gate","up","down"};int width=0;
    for(int k=0;k<3;++k){
        const QString name=QString("model.layers.0.mlp.experts.%1.%2_proj.weight").arg(slot).arg(names[k]);
        bool found=false;for(const auto&t:m.tensors)if(t.name==name){
            found=true;const int unit=t.dtype=="F32"?4:2;width=int(k==2?t.shape[1]:t.shape[0]);for(U64 i=0;i<t.elements;++i)value[k]<<numerical_oracle::decodeValue(raw.mid(int(t.offset+i*unit),unit),t.dtype);break;}
        assertTest(found,"independent forward needs all projections");
    }
    QVector<double> y(6,0.);
    for(int i=0;i<width;++i){double gate=0,up=0;for(int j=0;j<6;++j){gate+=value[0][i*6+j]*x[j];up+=value[1][i*6+j]*x[j];}
        double act=(gate/(1.+std::exp(-gate)))*up;for(int k=0;k<6;++k)y[k]+=value[2][k*width+i]*act;}
    return y;
}
}
void verifyNeutralWidth(const QDir&fixtures,const QString&tmp,const QString&proof){
    using namespace width_oracle;QDir d(tmp);auto b=readBinding(fixtures.filePath("small.binding.json"));
    const QVector<int> eight{0,1,2,3,4,5,6,7},five{0,2,4,5,7},padded{0,1,2,3,4,5,6,7,-1,-1};
    for(const auto&type:QStringList{"F32","F16","BF16"}){
        auto src=make(d.filePath(type+"-source-width.safetensors"),b,type,eight,{},true);
        auto arch=d.filePath(type+"-neutral.moex");exportExpertMoex(loadModel(src.path),src.b,0,arch);
        for(const auto&map:{five,padded}){
            QString id=type+"-"+QString::number(map.size());auto target=make(d.filePath(id+"-dest.safetensors"),b,type,map,src.b.sha,true);
            const auto plan=transferExpert(arch,target.path,target.b,2);assertTest(plan.allowed&&plan.widthMapping["destinationToSource"].toArray().size()==map.size(),"neutral width allowed "+id);
            auto js=plan.widthMapping["destinationToSource"].toArray();for(int j=0;j<map.size();++j)assertTest(map[j]<0?js[j].isNull():js[j].toInt(-1)==map[j],"exact target-to-source channel map");
            const auto out=d.filePath(id+"-staged.safetensors");auto receipt=transferExpert(arch,target.path,target.b,2,out,plan.manifest);
            auto expected=target.bytes;for(int k=0;k<3;++k)expected.replace(target.dest[k].first,target.dest[k].second,target.donor[k]);
            assertTest(readBytes(out)==expected&&readBytes(target.path)==target.bytes&&readBytes(src.path)==src.bytes,"full output, header/router and both inputs byte-identical to independent oracle "+id);
            for(int t=0;t<24;++t){QVector<double>x;for(int i=0;i<6;++i)x<<std::sin((t+1)*(i+1)*.37);
                const auto a=expert(src.path,0,x),z=expert(out,2,x);for(int i=0;i<6;++i)assertTest(std::abs(a[i]-z[i])<1e-12,"finite synthetic expert forward parity "+id);}
            auto rebound=target.b;rebound.sha=receipt.outputSha;rebound.source["sha256"]=rebound.sha;const auto eo=d.filePath(id+"-translated.moex");
            exportExpertMoex(loadModel(out),rebound,2,eo);auto archive=loadModel(eo);assertTest(archive.verifiedArchive&&archive.archiveManifest["source"].toObject()["intermediate"].toInt()==map.size(),"translated MOEX verifies its new logical width");
            if(type=="F32"&&map==five){QFile f(QDir(proof).filePath("neutral-contraction-receipt.json"));assertTest(f.open(QIODevice::WriteOnly|QIODevice::Truncate)&&f.write(QJsonDocument(receipt.json()).toJson())>0,"record contraction receipt");
                TransferReview review(plan,"8-channel expert.moex","5-channel witnessed derivative");review.show();QApplication::processEvents();assertTest(review.grab().save(QDir(proof).filePath("20-neutral-contract.png")),"capture actual neutral-channel dialog");}
        }
        if(type=="F32"){
            auto wrong=make(d.filePath("wrong-width-witness.safetensors"),b,type,five,src.b.sha,true,false,true);assertTest(!transferExpert(arch,wrong.path,wrong.b,2).allowed,"refuse false width witness");
            auto live=make(d.filePath("near-zero.safetensors"),b,type,eight,{},true,true);auto ma=d.filePath("near-zero.moex");exportExpertMoex(loadModel(live.path),live.b,0,ma);
            auto nontarget=make(d.filePath("near-zero-derivative.safetensors"),b,type,five,live.b.sha,true,true);
            auto refused=transferExpert(ma,nontarget.path,nontarget.b,2);assertTest(!refused.allowed&&refused.reason.contains("provably neutral"),"tiny nonzero channels never pruned");
        }
    }
}
