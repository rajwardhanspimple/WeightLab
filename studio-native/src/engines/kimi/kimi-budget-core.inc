namespace {
KimiAdapterPlane gatherAdapter(const KimiAdapterPlane&p,const QVector<int>&rows,const QVector<int>&cols){
    require(p.dims.size()==2&&!rows.isEmpty()&&!cols.isEmpty(),"Invalid BF16 gather geometry");KimiAdapterPlane out;out.name=p.name;out.dims={U64(rows.size()),U64(cols.size())};out.bytes.resize(2*rows.size()*cols.size());auto*dst=out.bytes.data();const auto*src=p.bytes.constData();for(int i=0;i<rows.size();++i){require(rows[i]>=0&&U64(rows[i])<p.dims[0],"BF16 selected row outside source");for(int j=0;j<cols.size();++j){require(cols[j]>=0&&U64(cols[j])<p.dims[1],"BF16 selected column outside source");std::memcpy(dst+2*(i*cols.size()+j),src+2*(U64(rows[i])*p.dims[1]+cols[j]),2);}}
    out.hash=digest(out.bytes);return out;
}
KimiAdapterPlane gatherNorm(const KimiAdapterPlane&p,const QVector<int>&rows){
    require(p.dims.size()==1,"Expected BF16 latent norm");KimiAdapterPlane out;out.name=p.name;out.dims={U64(rows.size())};out.bytes.resize(rows.size()*2);for(int i=0;i<rows.size();++i){require(rows[i]>=0&&U64(rows[i])<p.dims[0],"BF16 selected norm axis outside source");std::memcpy(out.bytes.data()+2*i,p.bytes.constData()+2*rows[i],2);}out.hash=digest(out.bytes);return out;
}
QVector<double> selectedMXProduct(const KimiStoredMatrix&m,const QVector<int>&rows,const QVector<int>&cols,const QVector<double>&x,const QString&phase,const Progress&pg){
    require(cols.size()==x.size()&&!rows.isEmpty()&&!cols.isEmpty()&&m.cols%32==0,"Invalid selected MXFP4 geometry");constexpr double values[]{0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};const auto*p=reinterpret_cast<const uchar*>(m.packed.constData()),*s=reinterpret_cast<const uchar*>(m.scales.constData());QVector<double>y(rows.size());
    for(int k=0;k<rows.size();++k){if(!(k&31))report(pg,phase,k,rows.size());int i=rows[k];require(i>=0&&i<m.rows,"Selected MXFP4 row outside source");double sum=0.;for(int j=0;j<cols.size();++j){int c=cols[j];require(c>=0&&c<m.cols,"Selected MXFP4 column outside source");const int e=s[i*(m.cols/32)+c/32];require(e!=255,"Reserved scale in selected Kimi group");const int byte=p[i*(m.cols/2)+c/2],code=(byte>>(4*(c%2)))&15;sum+=(values[code]*std::ldexp(1.,e-127))*x[j];}require(std::isfinite(sum),"Invalid selected MXFP4 value");y[k]=sum;}return y;
}
QVector<double> situProduct(QVector<double>g,const QVector<double>&u){require(g.size()==u.size(),"SiTU pair width mismatch");for(int i=0;i<g.size();++i){double x=g[i],e=std::exp(-std::abs(x)),p=x>=0?1./(1+e):e/(1+e);g[i]=4.*std::tanh(x/4.)*p*(25.*std::tanh(u[i]/25.));}return g;}
QVector<double> zeroEmbeddedNorm(const KimiAdapterPlane&p,const QVector<double>&latent,int originalL){
    require(originalL>=latent.size()&&p.bytes.size()==latent.size()*2,"Zero-embedded norm geometry");double square=0.;for(double y:latent)square+=y*y;const double inv=1/std::sqrt(square/originalL+1.e-5);require(std::isfinite(inv),"Nonfinite original-width zero-embedded norm");QVector<double> y(latent.size());for(int j=0;j<y.size();++j){y[j]=latent[j]*inv*kimiBF16Word(reinterpret_cast<const uchar*>(p.bytes.constData()+2*j));require(std::isfinite(y[j]),"Nonfinite selected norm value");}return y;
}
QVector<double> fullBudgetLatent(const KimiRegion&r,const QVector<double>&x,const Progress&pg,const QString&phase){return kimiLatentMatvec(r.matrix[1],situProduct(kimiLatentMatvec(r.matrix[0],x,phase+" · w1",pg),kimiLatentMatvec(r.matrix[2],x,phase+" · w3",pg)),phase+" · w2",pg);}
QVector<double> receiverSwiGLU(const FloatCapsule&c,const QVector<double>&x,const Progress&pg){
    const int H=c.binding.hidden,F=c.binding.intermediate;const auto&g=c.weights["gate.weight"],&u=c.weights["up.weight"],&d=c.weights["down.weight"];QVector<double>a(F),y(H);
    for(int i=0;i<F;++i){if(!(i&63))report(pg,"Original independent receiver gate/up",i,F);double x1=0,x2=0;for(int j=0;j<H;++j){x1+=g[i*H+j]*x[j];x2+=u[i*H+j]*x[j];}const double e=std::exp(-std::abs(x1));a[i]=(x1>=0?x1/(1+e):x1*e/(1+e))*x2;}
    for(int i=0;i<H;++i){if(!(i&63))report(pg,"Original independent receiver down",i,H);double z=0;for(int j=0;j<F;++j)z+=d[i*F+j]*a[j];require(std::isfinite(z),"Nonfinite receiver response");y[i]=z;}return y;
}
QJsonObject sourceDifference(const QVector<double>&a,const QVector<double>&b){
    require(a.size()==b.size(),"Comparison width mismatch");double aa=0,bb=0,d=0,max=0,dot=0;for(int k=0;k<a.size();++k){const double e=a[k]-b[k];d+=e*e;aa+=a[k]*a[k];bb+=b[k]*b[k];dot+=a[k]*b[k];max=qMax(max,std::abs(e));}require(std::isfinite(d)&&std::isfinite(aa)&&std::isfinite(bb)&&std::isfinite(dot),"Response norm outside budget");return{{"l2",std::sqrt(d)},{"maxAbs",max},{"relativeL2",aa>0?QJsonValue(std::sqrt(d/aa)):QJsonValue(QJsonValue::Null)},{"cosine",aa>0&&bb>0?QJsonValue(qBound(-1.,(dot/std::sqrt(aa))/std::sqrt(bb),1.)):QJsonValue(QJsonValue::Null)}};
}
QJsonObject touchedMXStorage(const QVector<int>&rows,const QVector<int>&cols){QSet<int> byte,scale;for(int i:cols){byte.insert(i/2);scale.insert(i/32);}return{{"logicalCoefficients",double(U64(rows.size())*cols.size())},{"originalPackedByteAddresses",double(U64(rows.size())*byte.size())},{"originalScaleByteAddresses",double(U64(rows.size())*scale.size())}};}
}
namespace {
struct KimiBudgetRows{QJsonArray maps,comparisons;};
KimiBudgetRows compareSourceBudget(const KimiCapsuleCapture&source,const KimiAdapters&a,int h,int f,int l,const QStringList&names,const QVector<QVector<double>>&vectors,const QVector<QVector<double>>&receiverOut,const Progress&pg){
    constexpr int H=7168,L=3584,F=3072;require(h>0&&h<=L&&l>0&&l<=L&&f>0&&f<=F&&names.size()==vectors.size()&&receiverOut.size()==vectors.size(),"Invalid declared source budget/response geometry");
    const auto allL=declaredCoordinates(L,L,false);QJsonArray maps,result;const auto&r=source.region;
    for(int strategy=0;strategy<2;++strategy){bool spread=strategy==1;const QString mapName=spread?"uniform-floor-spread":"prefix";const auto ext=declaredCoordinates(H,h,spread),lat=declaredCoordinates(L,l,spread),ff=declaredCoordinates(F,f,spread);
        const auto fullDown=gatherAdapter(a.parts[0],allL,ext),fullUp=gatherAdapter(a.parts[2],ext,allL),smallDown=gatherAdapter(a.parts[0],lat,ext),smallUp=gatherAdapter(a.parts[2],ext,lat),smallNorm=gatherNorm(a.parts[1],lat);
        maps<<QJsonObject{{"map",mapName},{"externalInputAndOutput",declaredMapReceipt(ext)},{"budgetLatent",declaredMapReceipt(lat)},{"budgetIntermediate",declaredMapReceipt(ff)},{"gatheredFullDownSHA256",fullDown.hash},{"gatheredFullUpSHA256",fullUp.hash},{"gatheredBudgetDownSHA256",smallDown.hash},{"gatheredBudgetUpSHA256",smallUp.hash},{"gatheredBudgetNormSHA256",smallNorm.hash},{"fullGatheredBF16Bytes",double(fullDown.bytes.size()+fullUp.bytes.size()+a.parts[1].bytes.size())},{"budgetGatheredBF16Bytes",double(smallDown.bytes.size()+smallUp.bytes.size()+smallNorm.bytes.size())},{"selectedW1",touchedMXStorage(ff,lat)},{"selectedW3",touchedMXStorage(ff,lat)},{"selectedW2",touchedMXStorage(lat,ff)},{"fullExpertLogicalCoefficients",double(3ULL*L*F)},{"budgetExpertLogicalCoefficients",double(3ULL*l*f)},{"originalNormDenominator",L}};
        for(int n=0;n<vectors.size();++n){
            const auto&x=vectors[n];const QString phase=mapName+" · "+QString::number(n+1);
            auto fullInput=kimiAdapterProduct(fullDown,x,phase+" · gathered down",pg);auto fullLat=fullBudgetLatent(r,fullInput,pg,phase);auto fullY=kimiAdapterProduct(fullUp,kimiPostMixNorm(a.parts[1],fullLat,1e-5).first,phase+" · gathered up",pg);
            // Exact P injection and Q readback in the unmodified original residual operator:
            // compare actual independent full-axis down/up products, not an asserted map.
            QVector<double> injected(H,0.);for(int j=0;j<h;++j)injected[ext[j]]=x[j];auto originalInput=kimiAdapterProduct(a.parts[0],injected,phase+" · original full-axis down",pg);require(originalInput==fullInput,"Gathered down != explicit source injection");
            auto originalLat=fullBudgetLatent(r,originalInput,pg,phase+" · original");auto originalOut=kimiAdapterProduct(a.parts[2],kimiPostMixNorm(a.parts[1],originalLat,1e-5).first,phase+" · original full-axis up",pg);
            for(int j=0;j<h;++j)require(originalOut[ext[j]]==fullY[j],"Gathered up != explicit original readback");
            auto smallInput=kimiAdapterProduct(smallDown,x,phase+" · budget down",pg);
            auto smallMixed=situProduct(selectedMXProduct(r.matrix[0],ff,lat,smallInput,phase+" · budget gate",pg),selectedMXProduct(r.matrix[2],ff,lat,smallInput,phase+" · budget up",pg));
            auto smallLat=selectedMXProduct(r.matrix[1],lat,ff,smallMixed,phase+" · budget W2",pg);auto smallY=kimiAdapterProduct(smallUp,zeroEmbeddedNorm(smallNorm,smallLat,L),phase+" · budget residual up",pg);
            result<<QJsonObject{{"map",mapName},{"label",names[n]},{"fullWrapper",kimiLatentStage(fullY)},{"budgetWrapper",kimiLatentStage(smallY)},{"independentOriginalReceiver",kimiLatentStage(receiverOut[n])},{"budgetVsFullSource",sourceDifference(fullY,smallY)},{"fullWrapperExactInjectionReadback",true}};
        }
    }
    return {maps,result};
}
struct KimiCalibratedOutcome {
    QJsonObject basisCorrespondence;
    QJsonArray calibratedComparisons;
    QJsonObject nativeExport;
};
int peekCalibrationSourceWidth(const QString& path) {
    QFile f(path);
    require(f.open(QIODevice::ReadOnly), "Cannot open paired calibration file: " + path);
    QJsonParseError err;
    auto doc = QJsonDocument::fromJson(f.readAll(), &err);
    require(err.error == QJsonParseError::NoError && doc.isObject(), "Invalid paired calibration JSON: " + err.errorString());
    QJsonObject root = doc.object();
    QJsonObject obj = root.contains("pairedActivations") && root["pairedActivations"].isObject() ? root["pairedActivations"].toObject() : root;
    require(obj.contains("sourceSamples") && obj["sourceSamples"].isArray() && !obj["sourceSamples"].toArray().isEmpty(), "Paired calibration JSON missing non-empty sourceSamples");
    const auto firstRow = obj["sourceSamples"].toArray()[0];
    require(firstRow.isArray(), "Paired calibration sourceSamples[0] must be an array");
    return firstRow.toArray().size();
}
std::vector<double> dequantizeKimiMX(const KimiStoredMatrix& m) {
    require(m.rows > 0 && m.cols > 0 && m.cols % 32 == 0, "Invalid Kimi MXFP4 matrix dimensions");
    constexpr double values[]{0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
    const auto* p = reinterpret_cast<const uchar*>(m.packed.constData());
    const auto* s = reinterpret_cast<const uchar*>(m.scales.constData());
    std::vector<double> out(size_t(m.rows) * size_t(m.cols), 0.0);
    for (int i = 0; i < m.rows; ++i) {
        const size_t rowOff = size_t(i) * m.cols;
        const int scaleRow = i * (m.cols / 32);
        const int packRow = i * (m.cols / 2);
        for (int c = 0; c < m.cols; ++c) {
            const int e = s[scaleRow + c / 32];
            require(e != 255, "Reserved scale in Kimi MXFP4 block");
            const int byte = p[packRow + c / 2];
            const int code = (byte >> (4 * (c % 2))) & 15;
            out[rowOff + c] = values[code] * std::ldexp(1., e - 127);
        }
    }
    return out;
}
std::vector<double> decodeKimiBF16Plane(const KimiAdapterPlane& p) {
    require(p.dims.size() == 2, "Expected 2D Kimi BF16 plane");
    const size_t n = size_t(p.dims[0]) * size_t(p.dims[1]);
    std::vector<double> out(n, 0.0);
    const auto* ptr = reinterpret_cast<const uchar*>(p.bytes.constData());
    for (size_t i = 0; i < n; ++i) out[i] = kimiBF16Word(ptr + 2 * i);
    return out;
}
KimiCalibratedOutcome runKimiCalibratedAlignment(const KimiCapsuleCapture& source,
                                                 const KimiAdapters& a,
                                                 const std::vector<double>& tgtGate,
                                                 const std::vector<double>& tgtUp,
                                                 const std::vector<double>& tgtDown,
                                                 int h, int f, const QString& targetDtype,
                                                 const QStringList& names,
                                                 const QVector<QVector<double>>& vectors,
                                                 const QVector<QVector<double>>& receiverOut,
                                                 const QString& calibration,
                                                 const QString& exportOut,
                                                 const Progress& pg) {
    constexpr int H = 7168, L = 3584, F = 3072;
    const int dSrc = peekCalibrationSourceWidth(calibration);
    require(dSrc == L || dSrc == H, QString("Kimi calibration source width (%1) must be 3584 (latent) or 7168 (residual)").arg(dSrc));
    const auto cal = calibrated::loadPairedCalibrationJson(calibration, dSrc, h);
    report(pg, "Solving Kimi calibrated Procrustes basis transport", 1, 4);
    const auto fit = calibrated::solveRectangularProcrustes(cal.srcAct, cal.tgtAct, cal.tokens, dSrc, h, "whitened");

    std::vector<double> T_in, T_out;
    if (dSrc == H) {
        const auto downAd = decodeKimiBF16Plane(a.parts[0]); // [L, H]
        const auto upAd = decodeKimiBF16Plane(a.parts[2]);   // [H, L]
        T_in = calibrated::mulDense(downAd, L, H, fit.T, h); // [L, h]
        const auto Tt = calibrated::transposeDense(fit.T, H, h);
        T_out = calibrated::mulDense(Tt, h, H, upAd, L);     // [h, L]
    } else {
        T_in = fit.T;                                        // [L, h]
        T_out = calibrated::transposeDense(fit.T, L, h);     // [h, L]
    }

    report(pg, "Dequantizing Kimi MXFP4 expert and transporting into target basis", 2, 4);
    const auto w1 = dequantizeKimiMX(source.region.matrix[0]); // [F, L]
    const auto w2 = dequantizeKimiMX(source.region.matrix[1]); // [L, F]
    const auto w3 = dequantizeKimiMX(source.region.matrix[2]); // [F, L]
    const auto projGate = calibrated::mulDense(w1, F, L, T_in, h);
    const auto projUp = calibrated::mulDense(w3, F, L, T_in, h);
    const auto projDown = calibrated::mulDense(T_out, h, L, w2, F);

    report(pg, "Running coupled SwiGLU Hungarian neuron alignment", 3, 4);
    const auto aligned = calibrated::alignCoupledSwiGLUNeurons(projGate, projUp, projDown, F, tgtGate, tgtUp, tgtDown, f, h);
    const auto gEnc = calibrated::encodeFloatBuffer(aligned.gate, targetDtype);
    const auto uEnc = calibrated::encodeFloatBuffer(aligned.up, targetDtype);
    const auto dEnc = calibrated::encodeFloatBuffer(aligned.down, targetDtype);

    const bool calVerified = calibrated::isCalibrationVerified(fit, cal.srcAct, cal.tgtAct);
    KimiCalibratedOutcome out;
    out.basisCorrespondence = QJsonObject{
        {"status", calVerified ? "calibrated" : "unverified_degenerate_calibration"},
        {"verified", calVerified},
        {"method", "calibrated_procrustes_hungarian"},
        {"procrustesMode", fit.mode},
        {"calibrationSpace", dSrc == H ? "residual-7168" : "latent-3584"},
        {"tokens", cal.tokens},
        {"sourceDim", dSrc},
        {"targetDim", h},
        {"rankUsed", fit.rankUsed},
        {"alignmentResidual", fit.residual},
        {"orthogonalityError", fit.orthogonalityError},
        {"hungarianTotalCost", aligned.hungarianTotalCost},
        {"matchedNeurons", aligned.matchedNeurons},
        {"coupledSwiGLUPermutation", true},
        {"calibrationFileSHA256", cal.fileSha256},
        {"calibrationDataset", cal.calibrationDataset.isEmpty() ? QJsonValue(QJsonValue::Null) : QJsonValue(cal.calibrationDataset)},
        {"sourceCheckpoint", cal.sourceCheckpoint.isEmpty() ? QJsonValue(QJsonValue::Null) : QJsonValue(cal.sourceCheckpoint)},
        {"targetCheckpoint", cal.targetCheckpoint.isEmpty() ? QJsonValue(QJsonValue::Null) : QJsonValue(cal.targetCheckpoint)},
        {"gateSHA256", calibrated::sha256Hex(gEnc)},
        {"upSHA256", calibrated::sha256Hex(uEnc)},
        {"downSHA256", calibrated::sha256Hex(dEnc)},
        {"targetDtype", targetDtype},
        {"targetHidden", h},
        {"targetIntermediate", f}
    };
    for (int n = 0; n < vectors.size(); ++n) {
        const auto calY = calibrated::evalSwiGLU(aligned.gate, aligned.up, aligned.down, f, h, vectors[n]);
        out.calibratedComparisons << QJsonObject{
            {"label", names[n]},
            {"calibratedOutput", kimiLatentStage(calY)},
            {"calibratedVsReceiver", calibrated::vectorMetrics(calY, receiverOut[n])}
        };
    }
    if (!exportOut.isEmpty()) {
        require(calVerified,
                QString("Refusing --export-target '%1': calibration is unverified_degenerate_calibration (rankUsed=%2, residual=%3); zero output files written.")
                    .arg(exportOut).arg(fit.rankUsed).arg(fit.residual));
        report(pg, "Exporting native target SafeTensors expert", 4, 4);
        const auto exp = calibrated::exportNativeExpertSafeTensors(exportOut, aligned.gate, aligned.up, aligned.down, f, h, targetDtype);
        out.nativeExport = QJsonObject{
            {"path", exp.path},
            {"fileSHA256", exp.fileSha256},
            {"dtype", exp.dtype},
            {"hidden", exp.hidden},
            {"intermediate", exp.intermediate},
            {"bytes", double(exp.totalBytes)},
            {"gateSHA256", exp.gateSha256},
            {"upSHA256", exp.upSha256},
            {"downSHA256", exp.downSha256},
            {"customInferenceWrapper", false}
        };
    }
    return out;
}
}
QJsonObject studyKimiResidualBudget(const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const QString&receiver,const QString&inputs,const QString&expectedManifest,const QString&expectedReceiver,const Progress&pg,const QString&calibration,const QString&exportOut){
    if(calibration.isEmpty())require(exportOut.isEmpty(),"Native calibrated target export requires paired --calibration activations");
    auto source=captureKimiCapsule(capsule,expectedManifest,pg);const auto a=[&]{auto cat=readCatalog(index,pg);auto meta=readKimiMetadata(cat,config,header);return readPinnedKimiAdapters(cat,meta,adapter,pg);}();require(a.indexHash==source.region.indexDigest&&a.configHash==source.region.configDigest&&a.headerHash==source.region.headerDigest,"Kimi sources differ");
    const auto target=captureFloatCapsule(receiver,expectedReceiver,pg);const int H=7168,L=3584,F=3072,h=target.binding.hidden,f=target.binding.intermediate,l=h;
    require(h>0&&h<=L&&f>0&&f<=F,"Receiver budget must not exceed original latent/intermediate widths");
    QStringList names;QVector<QVector<double>> vectors;QString hash;readProbeInputs(h,inputs,names,vectors,hash);QVector<QVector<double>> receiverOut;for(const auto&x:vectors)receiverOut<<receiverSwiGLU(target,x,pg);
    const auto rows=compareSourceBudget(source,a,h,f,l,names,vectors,receiverOut,pg);
    QJsonValue basisCorrespondence("unknown");
    QJsonObject result{{"schema","weightlab.kimi-residual-budget/1"},{"sourceCapsuleSHA256",source.fileSHA},{"sourceManifestSHA256",source.model.manifestHash},{"adapterRangeSHA256",a.sourceHash},{"receiverManifestSHA256",target.m.manifestHash},{"receiverOriginalSourceSHA256",target.binding.sha},{"receiverHidden",h},{"receiverIntermediate",f},{"sourceResidual",H},{"sourceLatent",L},{"sourceIntermediate",F},{"budgetLatent",l},{"unitMixingWeight",1},{"inputFileSHA256",inputs.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(hash)},{"maps",rows.maps},{"comparisons",rows.comparisons},{"normalization","Original latent denominator 3584, omitted latent outputs treated as zero. Same epsilon 1e-5; not receiver runtime norm."},{"basisCorrespondence",basisCorrespondence},{"canStage",false},{"training",false},{"inference",false},{"scope","Two predeclared coordinate maps, exact gathered source external wrappers and physically selected budget approximations. Original independent receiver response is not an aligned comparator or quality metric. No selected winner, real router, model/token quality, or target write."}};
    if(!calibration.isEmpty()){
        const auto& gw=target.weights["gate.weight"],& uw=target.weights["up.weight"],& dw=target.weights["down.weight"];
        std::vector<double> tGate(gw.begin(),gw.end()),tUp(uw.begin(),uw.end()),tDown(dw.begin(),dw.end());
        const auto calRes=runKimiCalibratedAlignment(source,a,tGate,tUp,tDown,h,f,target.binding.precision,names,vectors,receiverOut,calibration,exportOut,pg);
        result["basisCorrespondence"]=calRes.basisCorrespondence;
        result["calibratedComparisons"]=calRes.calibratedComparisons;
        if(!calRes.nativeExport.isEmpty())result["nativeExport"]=calRes.nativeExport;
    }
    return result;
}
QJsonObject verifyKimiBudgetSyntheticMath(){
    const auto cols=declaredCoordinates(32,4,true),rows=declaredCoordinates(32,3,false);require(cols==QVector<int>{0,8,16,24}&&rows==QVector<int>{0,1,2},"Declared coordinate map control");KimiStoredMatrix m;m.cols=m.rows=32;m.packed.fill(0,512);m.scales.fill(char(127),32);m.packed[0]=char(4);m.packed[4]=char(2);QVector<double>x{2.,3.,0.,0.},injected(32,0.);for(int j=0;j<cols.size();++j)injected[cols[j]]=x[j];auto full=kimiLatentMatvec(m,injected,"test",{}),small=selectedMXProduct(m,rows,cols,x,"test",{});for(int j=0;j<rows.size();++j)require(full[rows[j]]==small[j],"Selected original word restriction differs from explicit injection");
    KimiAdapterPlane norm;norm.dims={2};norm.bytes=QByteArray::fromHex("803f0040");auto y=zeroEmbeddedNorm(norm,{3.,4.},32);require(std::abs(y[0]-3/std::sqrt(25./32+1e-5))<1e-12&&std::abs(y[1]-8/std::sqrt(25./32+1e-5))<1e-12,"Original-width omitted-zero norm changed");
    // Full positive control: all omitted channels/axes are exactly zero.
    // Preserving the original denominator is necessary even for this case.
    KimiRegion r;for(int k=0;k<3;++k){KimiStoredMatrix t;t.rows=t.cols=32;t.packed.fill(0,512);t.scales.fill(char(127),32);t.packed[0]=char(2);r.matrix<<t;}
    KimiAdapterPlane down,up,gamma;down.dims=up.dims={32,32};down.bytes.fill(0,2048);down.bytes[1]=char(0x3f);down.bytes[0]=char(0x80);up.bytes=down.bytes;gamma.dims={32};gamma.bytes.resize(64);for(int k=0;k<32;++k){gamma.bytes[2*k]=char(0x80);gamma.bytes[2*k+1]=char(0x3f);}
    auto ext=declaredCoordinates(32,4,false),lat=declaredCoordinates(32,4,false),ff=declaredCoordinates(32,3,false);QVector<double> ix(32,0.);ix[0]=1.;
    auto d0=kimiAdapterProduct(down,ix,"test",{}),v0=fullBudgetLatent(r,d0,{},"test"),o0=kimiAdapterProduct(up,kimiPostMixNorm(gamma,v0,1e-5).first,"test",{});
    auto d1=kimiAdapterProduct(gatherAdapter(down,lat,ext),{1.,0.,0.,0.},"test",{}),mix=situProduct(selectedMXProduct(r.matrix[0],ff,lat,d1,"test",{}),selectedMXProduct(r.matrix[2],ff,lat,d1,"test",{}));auto v1=selectedMXProduct(r.matrix[1],lat,ff,mix,"test",{});auto g1=gatherNorm(gamma,lat);auto o1=kimiAdapterProduct(gatherAdapter(up,ext,lat),zeroEmbeddedNorm(g1,v1,32),"test",{});
    QVector<double> expected;for(int j:ext)expected<<o0[j];require(expected==o1&&o1[0]!=0.,"Omitted-zero restricted chain not exact");auto wrong=kimiAdapterProduct(gatherAdapter(up,ext,lat),zeroEmbeddedNorm(g1,v1,4),"test",{});require(std::abs(wrong[0]-o1[0])>.1,"Control did not detect wrong kept-width norm denominator");
    auto row=[&](QString map,QVector<double> y){return QJsonObject{{"map",map},{"label","Manufactured omitted-zero control"},{"fullWrapper",kimiLatentStage(expected)},{"budgetWrapper",kimiLatentStage(y)},{"independentOriginalReceiver",kimiLatentStage(QVector<double>{0.,0.,0.,0.})},{"budgetVsFullSource",sourceDifference(expected,y)},{"fullWrapperExactInjectionReadback",true}};};
    return{{"schema","weightlab.kimi-residual-budget/1"},{"synthetic",true},{"receiverHidden",4},{"receiverIntermediate",3},{"budgetLatent",4},{"sourceResidual",32},{"sourceLatent",32},{"sourceIntermediate",32},{"maps",QJsonArray{QJsonObject{{"map","prefix"},{"fullGatheredBF16Bytes",520},{"budgetGatheredBF16Bytes",72},{"fullExpertLogicalCoefficients",3072},{"budgetExpertLogicalCoefficients",36}},QJsonObject{{"map","uniform-floor-spread"},{"fullGatheredBF16Bytes",520},{"budgetGatheredBF16Bytes",72},{"fullExpertLogicalCoefficients",3072},{"budgetExpertLogicalCoefficients",36}}}},{"comparisons",QJsonArray{row("prefix",o1),row("uniform-floor-spread",o1)}},{"canStage",false}};

}
