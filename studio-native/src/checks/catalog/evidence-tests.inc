#include "../routing/observed-routes-tests.inc"
void verifyEvidence(QApplication&app,const QString&tmp,const QString&proof){
    QJsonObject baseline{{"meanNll",2.},{"perplexity",std::exp(2.)}},treatment{{"meanNll",1.98},{"perplexity",std::exp(1.98)}};
    QJsonObject contrast{{"treatment","candidate"},{"reference","baseline"},{"gain",.02},{"confidenceInterval",QJsonArray{-.01,.05}},{"limitation",QJsonValue::Null}};
    QJsonObject slice{{"independentGroups",24},{"scoredTokens",480},{"arms",QJsonObject{{"baseline",baseline},{"identity",baseline},{"candidate",treatment}}},{"contrasts",QJsonArray{contrast}}};
    auto dom=slice;dom["domain"]="synthetic test";dom["independentGroups"]=8;dom["scoredTokens"]=160;auto withheld=contrast;withheld["confidenceInterval"]=QJsonValue::Null;withheld["limitation"]="sparse independent groups";dom["contrasts"]=QJsonArray{withheld};
    QJsonObject q{{"kind","causal-target-logprobs"},{"gainUnit","nats per scored token (reference NLL minus treatment NLL)"},{"overall",slice},{"domains",QJsonArray{dom}},
        {"uncertainty",QJsonObject{{"method","paired bootstrap"},{"confidence",.95},{"multiplicityAdjusted",false}}}};
    QJsonObject report{{"format","weightlab.expert-eval-report.v1"},{"status","scored"},{"evidence","model-output"},{"quality",q},
        {"experiment",QJsonObject{{"dataset",QJsonObject{{"id","Synthetic UI control"}}},{"runtime",QJsonObject{{"id","reference"}}},{"provenance","caller supplied"},{"inputSha256",QString(64,'1')}}},
        {"identityControl",QJsonObject{{"passed",true},{"groups",24},{"mismatchingGroups",0}}}};
    verifyObservedRoutes(app,report,tmp,proof);
    auto path=QDir(tmp).filePath("synthetic-report.json");putNew(path,QJsonDocument(report).toJson());auto r=readEvidence(path);
    assertTest(r.identity&&r.slices.size()==2&&r.slices[0].contrasts[0].low<0&&!r.slices[1].contrasts[0].hasInterval,"bounded report parsing and missing uncertainty");
    bool checked=false;QTimer::singleShot(0,&app,[&]{auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;auto*selector=d->findChild<QComboBox*>();auto*table=d->findChild<QTableWidget*>();auto*buttons=d->findChild<QDialogButtonBox*>();
        if(selector&&table&&buttons&&table->rowCount()==3&&selector->count()==2){
            QLabel*summary=nullptr;for(auto*l:d->findChildren<QLabel*>())if(l->accessibleName()=="Imported evidence interpretation")summary=l;const bool above=summary&&summary->isVisible()&&summary->mapTo(d,QPoint()).y()<d->height()/2&&summary->text().contains("NOT RERUN")&&summary->text().contains("No contrast");
            bool capture=above&&d->grab().save(QDir(proof).filePath("23-evidence-desk.png"));selector->setCurrentIndex(1);app.processEvents();for(auto*b:buttons->buttons())if(b->text()=="Copy comparison values")b->click();
            checked=capture&&d->isVisible()&&QApplication::clipboard()->text().contains("interval unavailable")&&QApplication::clipboard()->text().contains("8 independent groups");}
        d->reject();});showEvidenceDialog(r);assertTest(checked,"actual native domain selector / comparison copy without dismissing");
    auto rejects=[&](const QJsonObject&obj,const QString&tag){QString fn=QDir(tmp).filePath(tag+".json");putNew(fn,QJsonDocument(obj).toJson());try{readEvidence(fn);return false;}catch(const Error&){return true;}};
    auto conflicting=contrast;conflicting["gain"]=-.123;auto invalidSlice=slice;invalidSlice["contrasts"]=QJsonArray{conflicting};
    auto invalidReport=report;auto problem=q;problem["overall"]=invalidSlice;invalidReport["quality"]=problem;assertTest(rejects(invalidReport,"overall-gain-conflict"),"contradictory overall gain refused");
    auto invalidDomain=dom;invalidDomain["contrasts"]=QJsonArray{conflicting};problem=q;problem["domains"]=QJsonArray{invalidDomain};invalidReport["quality"]=problem;
    assertTest(rejects(invalidReport,"domain-gain-conflict"),"contradictory domain gain refused");
    auto invalidArms=slice["arms"].toObject();auto wrongPpl=treatment;wrongPpl["perplexity"]=2.;invalidArms["candidate"]=wrongPpl;invalidSlice=slice;invalidSlice["arms"]=invalidArms;
    problem=q;problem["overall"]=invalidSlice;invalidReport["quality"]=problem;assertTest(rejects(invalidReport,"perplexity-conflict"),"inconsistent NLL and perplexity refused");
    auto outside=contrast;outside["confidenceInterval"]=QJsonArray{-.06,-.03};auto goodSlice=slice;goodSlice["contrasts"]=QJsonArray{outside};auto goodQ=q;goodQ["overall"]=goodSlice;
    auto good=report;good["quality"]=goodQ;QString goodPath=QDir(tmp).filePath("interval-not-containing-point.json");putNew(goodPath,QJsonDocument(good).toJson());
    assertTest(readEvidence(goodPath).slices.first().contrasts.first().hasInterval,"interval need not contain point estimate");
    auto identityOff=report;identityOff["identityControl"]=QJsonObject{{"passed",false},{"groups",24},{"mismatchingGroups",1}};auto off=QDir(tmp).filePath("identity-fail.json");putNew(off,QJsonDocument(identityOff).toJson());assertTest(!readEvidence(off).identity,"failed identity disclosed");
    auto broken=report;broken["identityControl"]=QJsonObject{{"passed",true},{"groups",24},{"mismatchingGroups",1}};auto b=QDir(tmp).filePath("inconsistent-report.json");putNew(b,QJsonDocument(broken).toJson());bool denied=false;try{readEvidence(b);}catch(...){denied=true;}assertTest(denied,"inconsistent control is not endorsed");
    auto reversed=contrast;reversed["confidenceInterval"]=QJsonArray{.5,-.2};auto invalid=slice;invalid["contrasts"]=QJsonArray{reversed};auto badQ=q;badQ["overall"]=invalid;auto bad=report;bad["quality"]=badQ;
    auto invalidPath=QDir(tmp).filePath("bad-bounds.json");putNew(invalidPath,QJsonDocument(bad).toJson());denied=false;try{readEvidence(invalidPath);}catch(...){denied=true;}assertTest(denied,"reversed interval refused");
    auto withProv=report;QJsonObject cpEntry{{"configSha256",QString(64,'a')},{"shardHashes",QJsonObject{{"model.safetensors",QString(64,'b')}}}};
    withProv["checkpointProvenance"]=QJsonObject{{"baseline",cpEntry},{"candidate",cpEntry},{"datasetSha256",QString(64,'1')}};
    withProv["layerTelemetry"]=QJsonArray{QJsonObject{{"layerIndex",0},{"expertCount",4},{"topK",2},{"routedTokens",16},{"routingFrequencies",QJsonArray{0.25,0.25,0.25,0.25}},{"activationSummary",QJsonObject{{"meanOutputRms",1.0},{"baseOutputRms",1.0},{"meanCosineSimilarity",0.99},{"meanKlDivergence",0.01}}}}};
    auto provPath=QDir(tmp).filePath("sidecar-prov.json");putNew(provPath,QJsonDocument(withProv).toJson());auto rProv=readEvidence(provPath);
    assertTest(!rProv.checkpointProvenance.isEmpty()&&rProv.layerTelemetry.size()==1,"extended sidecar receipt provenance and layerTelemetry accepted");
    auto badProv=withProv;badProv["checkpointProvenance"]=QJsonObject{{"baseline",cpEntry},{"candidate",cpEntry},{"datasetSha256",QString(64,'f')}};
    assertTest(rejects(badProv,"tampered-dataset-hash"),"mismatched checkpointProvenance.datasetSha256 refused");
    auto noIdSlice=slice;noIdSlice["arms"]=QJsonObject{{"baseline",baseline},{"candidate",treatment}};
    auto noIdDom=dom;noIdDom["arms"]=QJsonObject{{"baseline",baseline},{"candidate",treatment}};
    auto noIdQ=q;noIdQ["overall"]=noIdSlice;noIdQ["domains"]=QJsonArray{noIdDom};
    auto noIdReport=report;noIdReport["quality"]=noIdQ;noIdReport["identityControl"]=QJsonObject{{"available",false},{"passed",false},{"groups",24},{"mismatchingGroups",24}};
    auto noIdPath=QDir(tmp).filePath("identity-unavailable.json");putNew(noIdPath,QJsonDocument(noIdReport).toJson());
    assertTest(!readEvidence(noIdPath).identity,"unavailable identity control disclosed as not passed");
    auto fakePass=noIdReport;fakePass["identityControl"]=QJsonObject{{"available",false},{"passed",true},{"groups",24},{"mismatchingGroups",0}};
    assertTest(rejects(fakePass,"unavailable-identity-pass"),"unavailable identity control cannot pass");
}
