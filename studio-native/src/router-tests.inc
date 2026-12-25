namespace router_oracle{
QVector<double> layer(const QString&path,const QVector<double>&x,QVector<int>*chosen=nullptr){
    const auto m=loadModel(path);const auto raw=readBytes(path);QVector<double> logits;
    for(const auto&t:m.tensors)if(t.name=="model.layers.0.mlp.gate.weight"){
        int numSlots=int(t.shape[0]),hidden=int(t.shape[1]),unit=t.dtype=="F32"?4:2;
        for(int s=0;s<numSlots;++s){double v=0;for(int j=0;j<hidden;++j)v+=x[j]*numerical_oracle::decodeValue(raw.mid(int(t.offset)+(s*hidden+j)*unit,unit),t.dtype);logits<<v;}}
    QVector<int> ids;for(int i=0;i<logits.size();++i)ids<<i;
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return logits[a]>logits[b];});
    assertTest(ids.size()==6,"known synthetic router shape");ids.resize(2);if(chosen)*chosen=ids;
    double hi=qMax(logits[ids[0]],logits[ids[1]]);double norm=std::exp(logits[ids[0]]-hi)+std::exp(logits[ids[1]]-hi);
    QVector<double> y(6,0.);for(int slot:ids){auto vals=width_oracle::expert(path,slot,x);for(int j=0;j<6;++j)y[j]+=std::exp(logits[slot]-hi)/norm*vals[j];}return y;
}
QByteArray expected(const Model&m,const QByteArray&raw,int a,int b,bool stacked){
    QByteArray out=raw;auto exchange=[&](int p,int q,int n){out.replace(p,n,raw.mid(q,n));out.replace(q,n,raw.mid(p,n));};
    QMap<QString,Tensor> map;for(const auto&t:m.tensors)map[t.name]=t;
    const auto gate=map.value("model.layers.0.mlp.gate.weight");const int routerStride=int(gate.bytes/6);exchange(int(gate.offset)+a*routerStride,int(gate.offset)+b*routerStride,routerStride);
    for(QString role:{"gate_proj","up_proj","down_proj"}){const auto prefix=QString("model.layers.0.mlp.experts.");
        if(stacked){auto t=map.value(prefix+role+".weight");require(t.shape.size()==3,"oracle stacked");int stride=int(t.bytes/6);exchange(int(t.offset)+a*stride,int(t.offset)+b*stride,stride);}
        else{auto u=map.value(prefix+QString::number(a)+"."+role+".weight"),v=map.value(prefix+QString::number(b)+"."+role+".weight");require(u.bytes>0&&u.bytes==v.bytes,"oracle split");exchange(int(u.offset),int(v.offset),int(u.bytes));}}
    return out;
}
}
void verifyRouterCore(const QDir&fd,const QString&tmp,const QString&proof){
    QDir d(tmp);using namespace router_oracle;
    for(const QString&name:QStringList{"small","repacked","derived"}){
        const auto path=fd.filePath(name+".safetensors");auto b=readBinding(fd.filePath(name+".binding.json"));auto m=loadModel(path);auto raw=readBytes(path);
        auto p=reindexSlots(path,b,0,4);assertTest(p.edits.size()==8&&p.planned+p.protectedBytes==quint64(raw.size())&&p.output.isEmpty(),"router plan counts two rows and six projection segments");
        const auto out=d.filePath(name+"-router-reindexed.safetensors");auto r=reindexSlots(path,b,0,4,out,p.review);
        assertTest(readBytes(out)==expected(m,raw,0,4,name!="small")&&readBytes(path)==raw&&r.outputSha==hashFile(out),"independent complete router+slot byte oracle: "+name);
        auto rebound=b;rebound.sha=r.outputSha;rebound.source["sha256"]=rebound.sha;auto inverse=reindexSlots(out,rebound,0,4);
        const auto back=d.filePath(name+"-router-restored.safetensors");reindexSlots(out,rebound,0,4,back,inverse.review);
        assertTest(readBytes(back)==raw,"second exchange restores every input byte");
        if(name!="small")continue;
        for(int t=0;t<32;++t){QVector<double>x;for(int j=0;j<6;++j)x<<std::sin((t+1)*(j+1)*.37)+.001*j;QVector<int>prior,after;
            auto beforeY=layer(path,x,&prior),afterY=layer(out,x,&after);for(int i=0;i<2;++i)assertTest(after[i]==(prior[i]==0?4:prior[i]==4?0:prior[i]),"router chooses permuted expert coordinate");
            for(int j=0;j<6;++j)assertTest(std::abs(beforeY[j]-afterY[j])<1e-12,"untied input routed layer output agrees");}
        QVector<double>tied(6,1.);auto y0=layer(path,tied),y1=layer(out,tied);double largest=0;
        for(int j=0;j<6;++j)largest=qMax(largest,std::abs(y0[j]-y1[j]));
        assertTest(largest>1e-8,"index tie-break can change actual output");
        QFile receipt(QDir(proof).filePath("router-reindex-receipt.json"));assertTest(receipt.open(QIODevice::WriteOnly|QIODevice::Truncate)&&receipt.write(QJsonDocument(r.json()).toJson())>0,"save router receipt");
        bool denied=false;try{reindexSlots(path,b,0,0);}catch(...){denied=true;}assertTest(denied,"duplicate slot IDs refused");
        denied=false;auto cl=d.filePath("arriving-router.safetensors");try{reindexSlots(path,b,0,4,cl,p.review,[&](const QString&phase,U64,U64){if(phase=="Committing reindexed checkpoint")putNew(cl,"another producer");return true;});}catch(...){denied=true;}
        assertTest(denied&&readBytes(cl)=="another producer","late output preserved during router edit");
        denied=false;auto missing=d.filePath("wrong-plan.safetensors");try{reindexSlots(path,b,0,3,missing,p.review);}catch(...){denied=true;}assertTest(denied&&!QFileInfo::exists(missing),"review ID binds exact pair");

        // Verify calibrated router-row staging into native mlp.gate.weight
        const Tensor*gateT=nullptr;for(const auto&t:m.tensors)if(t.name=="model.layers.0.mlp.gate.weight")gateT=&t;
        assertTest(gateT!=nullptr,"synthetic fixture has mlp.gate.weight");
        const int rowBytes=int(gateT->bytes/6);
        QByteArray calRow(rowBytes,Qt::Uninitialized);
        for(int j=0;j<b.hidden;++j){
            const float v=float(0.15*(j+1)-0.35);
            quint32 bits;std::memcpy(&bits,&v,4);
            if(gateT->dtype=="F32")qToLittleEndian<quint32>(bits,reinterpret_cast<uchar*>(calRow.data()+j*4));
            else if(gateT->dtype=="BF16")qToLittleEndian<quint16>(quint16((bits+0x7fffu+((bits>>16)&1u))>>16),reinterpret_cast<uchar*>(calRow.data()+j*2));
            else{const quint16 sign=quint16((bits>>16)&0x8000u);const int e=int((bits>>23)&255)-127;const quint32 frac=bits&0x7fffffu;
                const quint16 h=e>15?quint16(sign|0x7c00):e<-14?sign:quint16(sign|((e+15)<<10)|(frac>>13));
                qToLittleEndian<quint16>(h,reinterpret_cast<uchar*>(calRow.data()+j*2));}
        }
        const QString beforeRowSha=QString::fromLatin1(QCryptographicHash::hash(raw.mid(int(gateT->offset)+2*rowBytes,rowBytes),QCryptographicHash::Sha256).toHex());
        const QString afterRowSha=QString::fromLatin1(QCryptographicHash::hash(calRow,QCryptographicHash::Sha256).toHex());
        const QJsonObject calReceipt{
            {"schema","weightlab.router-calibration-receipt/1"},
            {"status","calibrated"},
            {"routerUpdated",true},
            {"sourceSHA256",b.sha},
            {"layerIndex",b.layer},
            {"targetExpertIndex",2},
            {"routerTensorName",gateT->name},
            {"routerDtype",gateT->dtype},
            {"hiddenDim",b.hidden},
            {"sampleCount",32},
            {"activationProvenance","synthetic-authentic-fixture/v1"},
            {"ridgeLambda",0.01},
            {"preTopKOccupancy",0.25},
            {"postTopKOccupancy",0.25},
            {"preMeanSoftmaxMass",0.18},
            {"postMeanSoftmaxMass",0.19},
            {"beforeRowSha256",beforeRowSha},
            {"afterRowSha256",afterRowSha}
        };
        const auto stagePlan=stageCalibratedRouterRow(path,b,2,calRow,calReceipt);
        assertTest(stagePlan.output.isEmpty()&&stagePlan.rowBytes==U64(rowBytes)&&stagePlan.rowBytes+stagePlan.protectedBytes==U64(raw.size())&&stagePlan.tensorName=="model.layers.0.mlp.gate.weight","calibrated router row read-only plan");
        const auto stageOut=d.filePath(name+"-router-calibrated.safetensors");
        const auto staged=stageCalibratedRouterRow(path,b,2,calRow,calReceipt,stageOut,stagePlan.review);
        QByteArray expectedCal=raw;expectedCal.replace(int(gateT->offset)+2*rowBytes,rowBytes,calRow);
        assertTest(readBytes(stageOut)==expectedCal&&readBytes(path)==raw&&staged.outputSha==hashFile(stageOut),"calibrated router row exact byte oracle: "+name);
        assertTest(loadModel(stageOut).headerHash==m.headerHash,"calibrated router row preserves exact SafeTensors header hash");
        assertTest(staged.json()["calibrationReceipt"].toObject()["afterRowSHA256"].toString()==staged.afterRowSha,"calibration receipt records afterRowSHA256");
        assertTest(staged.json()["calibrationReceipt"].toObject()["sourceSHA256"].toString()==b.sha,"calibration receipt records bound sourceSHA256");
        // Fail closed on absent receipt and unrelated/mismatched receipts (checkpoint, layer, slot, row, metadata)
        denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,QJsonObject{});}catch(...){denied=true;}assertTest(denied,"absent calibration receipt refused");
        {QJsonObject bad=calReceipt;bad["status"]="skipped";denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"non-calibrated receipt status refused");}
        {QJsonObject bad=calReceipt;bad["routerUpdated"]=false;denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"receipt with routerUpdated=false refused");}
        {QJsonObject bad=calReceipt;bad["sourceSHA256"]=QString(64,'0');denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"mismatched checkpoint sourceSHA256 refused");}
        {QJsonObject bad=calReceipt;bad["layerIndex"]=b.layer+1;denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"mismatched receipt layerIndex refused");}
        {QJsonObject bad=calReceipt;bad["targetExpertIndex"]=3;denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"mismatched receipt targetExpertIndex refused");}
        {QJsonObject bad=calReceipt;bad["beforeRowSha256"]=QString::fromLatin1(QCryptographicHash::hash(raw.mid(int(gateT->offset)+3*rowBytes,rowBytes),QCryptographicHash::Sha256).toHex());denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"mismatched receipt beforeRowSha256 refused");}
        {QJsonObject bad=calReceipt;bad["afterRowSha256"]=QString(64,'f');denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"mismatched receipt afterRowSha256 refused");}
        {QJsonObject bad=calReceipt;bad["activationProvenance"]="none";denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"unauthentic activationProvenance refused");}
        {QJsonObject bad=calReceipt;bad["ridgeLambda"]=0.0;denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"non-positive ridgeLambda refused");}
        {QJsonObject bad=calReceipt;bad["routerTensorName"]="model.layers.0.block_sparse_moe.router.layer.weight";denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,bad);}catch(...){denied=true;}assertTest(denied,"mismatched routerTensorName refused");}
        // Fail closed on wrong length, non-finite value, mismatched review, and existing destination
        denied=false;try{stageCalibratedRouterRow(path,b,2,calRow.left(rowBytes-1),calReceipt);}catch(...){denied=true;}assertTest(denied,"wrong calibrated row byte length refused");
        QByteArray badNan=calRow;badNan[0]=char(0xff);badNan[1]=char(0xff);if(rowBytes>=4){badNan[2]=char(0xff);badNan[3]=char(0x7f);}
        denied=false;try{stageCalibratedRouterRow(path,b,2,badNan,calReceipt);}catch(...){denied=true;}assertTest(denied,"non-finite calibrated router row refused");
        denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,calReceipt,d.filePath(name+"-bad-review.safetensors"),"0000000000000000000000000000000000000000000000000000000000000000");}catch(...){denied=true;}assertTest(denied,"mismatched calibration review refused");
        denied=false;try{stageCalibratedRouterRow(path,b,2,calRow,calReceipt,stageOut,stagePlan.review);}catch(...){denied=true;}assertTest(denied,"existing output overwrite refused for calibrated router row");
    }
}
void verifyRouterUi(MainWindow&w,const QString&proof){
    QPushButton*action=nullptr;for(auto*btn:w.findChildren<QPushButton*>())if(btn->accessibleName()=="Exchange router and expert slots")action=btn;
    assertTest(action&&action->isEnabled(),"bound target enables actual router operation");bool seen=false,guarded=false;
    QTimer::singleShot(0,&w,[&]{
        auto*dialog=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!dialog)return;auto boxes=dialog->findChildren<QSpinBox*>();
        auto*buttons=dialog->findChild<QDialogButtonBox*>();if(boxes.size()==2&&buttons){QAbstractButton*review=nullptr;for(auto*act:buttons->buttons())if(buttons->buttonRole(act)==QDialogButtonBox::AcceptRole)review=act;
            seen=review&&review->isEnabled();boxes[1]->setValue(boxes[0]->value());guarded=review&&!review->isEnabled();boxes[1]->setValue(4);
            seen=seen&&review&&review->isEnabled()&&dialog->grab().save(QDir(proof).filePath("21-router-pair.png"));}
        dialog->reject();
    });
    action->click();assertTest(seen&&guarded,"native router pair picker refuses identical slots and restores reachable review");
}
