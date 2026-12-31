// This is a declared operator on coordinates, not a fitted or inferred basis change.
namespace {
struct CoordinateExpert {
    int h=0,f=0,unit=0; QString dtype,sha,manifest; QJsonObject origin;
    QByteArray gate,up,down;
};
CoordinateExpert captureCoordinateExpert(const QString&p,const QString&expected,const Progress&pg){
    QFile file(p);require(file.open(QIODevice::ReadOnly)&&file.size()>64&&U64(file.size())<=64*MiB,"Choose a complete float MOEX no larger than 64 MiB");
    require(exact(file,0,4)=="MOEX","Projection study requires a verified float MOEX, not a checkpoint or portable wrapper");
    const auto m=readModelOpen(file,p,pg);require(m.verifiedArchive&&(expected.isEmpty()||m.manifestHash==expected),"Selected archive identity changed; reopen");
    const auto b=parseBinding(m.archiveManifest["source"].toObject());CoordinateExpert w;
    w.h=b.hidden;w.f=b.intermediate;w.dtype=b.precision;w.unit=w.dtype=="F32"?4:2;w.manifest=m.manifestHash;
    require((w.dtype=="BF16"||w.dtype=="F16"||w.dtype=="F32")&&w.h>0&&w.f>0&&w.h<=4096&&w.f<=4096&&U64(w.h)*w.f<=2097152&&m.tensors.size()==3,"Only bounded three-matrix float SwiGLU archives are supported");
    const auto chunks=m.archiveManifest["chunks"].toArray();QCryptographicHash captured(QCryptographicHash::Sha256);auto header=exact(file,0,m.headerBytes);require(digest(header)==m.headerHash&&digest(header.mid(64))==m.manifestHash,"Archive header changed before capture");captured.addData(header);
    for(int i=0;i<3;i++){
        const auto&t=m.tensors[i];bool down=t.name=="down.weight";auto*raw=down?&w.down:t.name=="up.weight"?&w.up:t.name=="gate.weight"?&w.gate:nullptr;
        require(raw&&raw->isEmpty()&&t.dtype==w.dtype&&t.shape==QVector<U64>{U64(down?w.h:w.f),U64(down?w.f:w.h)},"Invalid or duplicate stored projection");
        *raw=exact(file,t.offset,t.bytes);captured.addData(*raw);require(digest(*raw)==chunks[i].toObject()["sha256"].toString(),"Stored projection changed");
        for(int j=0;j<w.h*w.f;j++){if(!(j&131071))report(pg,"Validating stored "+t.name,j,w.h*w.f);require(std::isfinite(decode(reinterpret_cast<const uchar*>(raw->constData()+j*w.unit),w.dtype)),"Non-finite source coefficient");}
    }
    w.sha=hashSegment(file,0,m.fileBytes,nullptr,nullptr,pg,"Confirming complete archive identity");
    require(w.sha==QString::fromLatin1(captured.result().toHex())&&U64(file.size())==m.fileBytes&&hashSegment(file,0,m.headerBytes,nullptr,nullptr,pg,"Rechecking archive header")==m.headerHash,"Archive changed during study");
    w.origin={{"archiveSHA256",w.sha},{"manifestSHA256",w.manifest},{"declaredCheckpoint",b.source["checkpoint"]},{"declaredSourceSHA256",b.sha},{"declaredBasis",b.source["basisSha256"]},{"archiveProfile",b.source["profile"]},{"layer",b.layer},{"slot",m.archiveManifest["slot"]},{"hidden",w.h},{"intermediate",w.f},{"dtype",w.dtype}};
    return w;
}
CoordinateExpert coordinateBank(const CoordinateExpert&s,int h,int f,int parity,const Progress&pg){
    require(h>0&&s.h==2*h&&f>=1&&f<=s.f&&(parity==0||parity==1),"Unsupported declared projection geometry");CoordinateExpert p;p.h=h;p.f=f;p.dtype=s.dtype;p.unit=s.unit;int u=s.unit;
    p.gate.resize(h*f*u);p.up.resize(h*f*u);p.down.resize(h*f*u);
    for(int i=0;i<f;i++){if(!(i&63))report(pg,"Projecting stored input coordinates",i,f);
        for(int j=0;j<h;j++){int from=(i*s.h+2*j+parity)*u,to=(i*h+j)*u;std::memcpy(p.gate.data()+to,s.gate.constData()+from,u);std::memcpy(p.up.data()+to,s.up.constData()+from,u);}}
    for(int j=0;j<h;j++){int from=(2*j+parity)*s.f*u;std::memcpy(p.down.data()+j*f*u,s.down.constData()+from,f*u);}
    return p;
}
QString coordinateMapHash(int n,int stride,int offset){
    QByteArray ids(4*n,Qt::Uninitialized);for(int j=0;j<n;j++){quint32 v=quint32(stride*j+offset);for(int k=0;k<4;k++)ids[4*j+k]=char((v>>(8*k))&255);}return digest(ids);
}
QJsonObject coordinateContract(const CoordinateExpert&p,int parity){
    return {{"hidden",p.h},{"intermediate",p.f},{"dtype",p.dtype},{"inputSourceIndicesU32LESHA256",coordinateMapHash(p.h,2,parity)},{"outputSourceIndicesU32LESHA256",coordinateMapHash(p.h,2,parity)},{"intermediateSourceIndicesU32LESHA256",coordinateMapHash(p.f,1,0)},{"parity",parity},{"gateSHA256",digest(p.gate)},{"upSHA256",digest(p.up)},{"downSHA256",digest(p.down)},{"storedBytes",p.gate.size()+p.up.size()+p.down.size()}};
}
QVector<double> coordinateForward(const CoordinateExpert&w,const QVector<double>&x,const Progress&pg){
    require(x.size()==w.h,"Wrong receiver coordinate count");QVector<double> z(w.f),y(w.h);const auto scalar=[&](const QByteArray&v,int q){return decode(reinterpret_cast<const uchar*>(v.constData()+q*w.unit),w.dtype);};
    for(int i=0;i<w.f;i++){if(!(i&63))report(pg,"Evaluating declared SwiGLU coordinates",i,w.f);double a=0,b=0;for(int j=0;j<w.h;j++){a+=scalar(w.gate,i*w.h+j)*x[j];b+=scalar(w.up,i*w.h+j)*x[j];}double e=std::exp(-std::abs(a));z[i]=(a>=0?a/(1+e):a*e/(1+e))*b;}
    for(int j=0;j<w.h;j++){if(!(j&63))report(pg,"Reading projected response",j,w.h);double v=0;for(int i=0;i<w.f;i++)v+=scalar(w.down,j*w.f+i)*z[i];require(std::isfinite(v),"Nonfinite diagnostic response");y[j]=v;}return y;
}
QJsonObject coordinateDistance(const QVector<double>&a,const QVector<double>&b){
    double ss=0,ref=0,peak=0;for(int j=0;j<a.size();j++){double d=a[j]-b[j];ss+=d*d;ref+=b[j]*b[j];peak=qMax(peak,std::abs(d));}
    return {{"rms",std::sqrt(ss/a.size())},{"maxAbs",peak},{"relativeL2",ref>0?QJsonValue(std::sqrt(ss/ref)):QJsonValue(QJsonValue::Null)}};
}
std::vector<double> decodeCoordinateBuffer(const QByteArray& raw, int count, int unit, const QString& dtype) {
    std::vector<double> out(size_t(count), 0.0);
    for (int i = 0; i < count; ++i) {
        out[size_t(i)] = decode(reinterpret_cast<const uchar*>(raw.constData() + i * unit), dtype);
    }
    return out;
}
}
QJsonObject compareCoordinateProjection(const QString&source,const QString&receiver,const QString&vectors,const QString&expected,const Progress&pg,const QString&calibration,const QString&exportOut){
    if(calibration.isEmpty())require(exportOut.isEmpty(),"Native calibrated target export requires paired --calibration activations");
    const auto s=captureCoordinateExpert(source,expected,pg),r=captureCoordinateExpert(receiver,{},pg);
    require(s.h==2*r.h&&s.f==2*r.f,"Expected a source exactly twice the receiver's hidden and intermediate widths; no automatic fitting or padding");
    QVector<CoordinateExpert> banks;QJsonArray maps;
    for(int parity:{0,1})for(int f:{s.f,r.f}){auto b=coordinateBank(s,r.h,f,parity,pg);maps<<coordinateContract(b,parity);banks<<std::move(b);}

    bool hasCalibrated=!calibration.isEmpty();
    calibrated::AlignedExpertWeights aligned;
    QJsonValue basisCorrespondence("unknown; not estimated");
    QJsonObject nativeExportJson;
    if(hasCalibrated){
        report(pg,"Loading paired calibration activations",0,4);
        const auto cal=calibrated::loadPairedCalibrationJson(calibration,s.h,r.h);
        report(pg,"Solving calibrated Procrustes basis transport",1,4);
        const auto fit=calibrated::solveRectangularProcrustes(cal.srcAct,cal.tgtAct,cal.tokens,s.h,r.h,"whitened");
        const auto sGate=decodeCoordinateBuffer(s.gate,s.f*s.h,s.unit,s.dtype);
        const auto sUp=decodeCoordinateBuffer(s.up,s.f*s.h,s.unit,s.dtype);
        const auto sDown=decodeCoordinateBuffer(s.down,s.h*s.f,s.unit,s.dtype);
        const auto rGate=decodeCoordinateBuffer(r.gate,r.f*r.h,r.unit,r.dtype);
        const auto rUp=decodeCoordinateBuffer(r.up,r.f*r.h,r.unit,r.dtype);
        const auto rDown=decodeCoordinateBuffer(r.down,r.h*r.f,r.unit,r.dtype);
        report(pg,"Transporting expert weights and aligning SwiGLU neurons",2,4);
        const auto projGate=calibrated::mulDense(sGate,s.f,s.h,fit.T,r.h);
        const auto projUp=calibrated::mulDense(sUp,s.f,s.h,fit.T,r.h);
        const auto Tt=calibrated::transposeDense(fit.T,s.h,r.h);
        const auto projDown=calibrated::mulDense(Tt,r.h,s.h,sDown,s.f);
        aligned=calibrated::alignCoupledSwiGLUNeurons(projGate,projUp,projDown,s.f,rGate,rUp,rDown,r.f,r.h);
        const auto gEnc=calibrated::encodeFloatBuffer(aligned.gate,r.dtype);
        const auto uEnc=calibrated::encodeFloatBuffer(aligned.up,r.dtype);
        const auto dEnc=calibrated::encodeFloatBuffer(aligned.down,r.dtype);
        const bool calVerified=calibrated::isCalibrationVerified(fit,cal.srcAct,cal.tgtAct);
        basisCorrespondence=QJsonObject{
            {"status",calVerified?"calibrated":"unverified_degenerate_calibration"},
            {"verified",calVerified},
            {"method","calibrated_procrustes_hungarian"},
            {"procrustesMode",fit.mode},
            {"tokens",cal.tokens},
            {"sourceDim",s.h},
            {"targetDim",r.h},
            {"rankUsed",fit.rankUsed},
            {"alignmentResidual",fit.residual},
            {"orthogonalityError",fit.orthogonalityError},
            {"hungarianTotalCost",aligned.hungarianTotalCost},
            {"matchedNeurons",aligned.matchedNeurons},
            {"coupledSwiGLUPermutation",true},
            {"calibrationFileSHA256",cal.fileSha256},
            {"calibrationDataset",cal.calibrationDataset.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(cal.calibrationDataset)},
            {"sourceCheckpoint",cal.sourceCheckpoint.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(cal.sourceCheckpoint)},
            {"targetCheckpoint",cal.targetCheckpoint.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(cal.targetCheckpoint)},
            {"gateSHA256",calibrated::sha256Hex(gEnc)},
            {"upSHA256",calibrated::sha256Hex(uEnc)},
            {"downSHA256",calibrated::sha256Hex(dEnc)},
            {"targetDtype",r.dtype},
            {"targetHidden",r.h},
            {"targetIntermediate",r.f}
        };
        if(!exportOut.isEmpty()){
            require(calVerified,QString("Refusing --export-target '%1': calibration is unverified_degenerate_calibration (rankUsed=%2, residual=%3); zero output files written.").arg(exportOut).arg(fit.rankUsed).arg(fit.residual));
            report(pg,"Writing native target SafeTensors expert",3,4);
            const auto exp=calibrated::exportNativeExpertSafeTensors(exportOut,aligned.gate,aligned.up,aligned.down,r.f,r.h,r.dtype);
            nativeExportJson=QJsonObject{
                {"path",exp.path},
                {"fileSHA256",exp.fileSha256},
                {"dtype",exp.dtype},
                {"hidden",exp.hidden},
                {"intermediate",exp.intermediate},
                {"bytes",double(exp.totalBytes)},
                {"gateSHA256",exp.gateSha256},
                {"upSHA256",exp.upSha256},
                {"downSHA256",exp.downSha256},
                {"customInferenceWrapper",false}
            };
        }
    }

    QStringList labels;QVector<QVector<double>> xs;QString inputHash;readProbeInputs(r.h,vectors,labels,xs,inputHash);QJsonArray rows;
    QStringList ids{"evenFull","evenCrop","oddFull","oddCrop"};auto arr=[](const QVector<double>&v){QJsonArray a;for(double x:v)a<<x;return a;};
    for(int i=0;i<xs.size();i++){auto target=coordinateForward(r,xs[i],pg);QVector<QVector<double>> ys;QJsonObject out{{"receiver",arr(target)}},errors;
        for(int k=0;k<4;k++){ys<<coordinateForward(banks[k],xs[i],pg);out[ids[k]]=arr(ys[k]);}
        for(int k=0;k<4;k++)errors[ids[k]+"VsReceiver"]=coordinateDistance(ys[k],target);
        if(hasCalibrated){
            auto calY=calibrated::evalSwiGLU(aligned.gate,aligned.up,aligned.down,r.f,r.h,xs[i]);
            out["calibrated"]=arr(calY);
            errors["calibratedVsReceiver"]=calibrated::vectorMetrics(calY,target);
        }
        errors["evenCropVsFull"]=coordinateDistance(ys[1],ys[0]);errors["oddCropVsFull"]=coordinateDistance(ys[3],ys[2]);
        errors["evenCropVsOddCrop"]=coordinateDistance(ys[1],ys[3]);rows<<QJsonObject{{"label",labels[i]},{"coordinates",out},{"deltas",errors}};}
    QJsonObject result{{"schema","weightlab.coordinate-projection/1"},{"source",s.origin},{"receiver",r.origin},{"maps",maps},{"mapOrder",QJsonArray::fromStringList(ids)},{"mapping","For parity p: inject receiver j into source 2j+p; read output 2j+p. Keep all or first K source intermediate channels. Matrix orientation [out,in]."},{"basisCorrespondence",basisCorrespondence},{"training",false},{"canStage",false},{"modifiedCheckpoint",false},{"inputSHA256",inputHash.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(inputHash)},{"vectors",rows},{"scope",hasCalibrated?"Calibrated Procrustes basis transport + coupled SwiGLU Hungarian neuron alignment alongside isolated declared coordinate operators.":"Isolated declared coordinate operators only. Receiver is a numerical comparator, not a gold label. No target-router, token, language-quality or useful-transfer evidence."}};
    if(!nativeExportJson.isEmpty())result["nativeExport"]=nativeExportJson;
    return result;
}
