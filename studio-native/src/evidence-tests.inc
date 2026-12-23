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
    auto path=QDir(tmp).filePath("synthetic-report.json");putNew(path,QJsonDocument(report).toJson());auto r=readEvidence(path);
    assertTest(r.identity&&r.slices.size()==2&&r.slices[0].contrasts[0].low<0&&!r.slices[1].contrasts[0].hasInterval,"bounded report parsing and missing uncertainty");
    bool checked=false;QTimer::singleShot(0,&app,[&]{auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;auto*selector=d->findChild<QComboBox*>();auto*table=d->findChild<QTableWidget*>();auto*buttons=d->findChild<QDialogButtonBox*>();
        if(selector&&table&&buttons&&table->rowCount()==3&&selector->count()==2){
            bool capture=d->grab().save(QDir(proof).filePath("23-evidence-desk.png"));selector->setCurrentIndex(1);app.processEvents();for(auto*b:buttons->buttons())if(b->text()=="Copy comparison values")b->click();
            checked=capture&&d->isVisible()&&QApplication::clipboard()->text().contains("interval unavailable")&&QApplication::clipboard()->text().contains("8 independent groups");}
        d->reject();});showEvidenceDialog(r);assertTest(checked,"actual native domain selector / comparison copy without dismissing");
    auto identityOff=report;identityOff["identityControl"]=QJsonObject{{"passed",false},{"groups",24},{"mismatchingGroups",1}};auto off=QDir(tmp).filePath("identity-fail.json");putNew(off,QJsonDocument(identityOff).toJson());assertTest(!readEvidence(off).identity,"failed identity disclosed");
    auto broken=report;broken["identityControl"]=QJsonObject{{"passed",true},{"groups",24},{"mismatchingGroups",1}};auto b=QDir(tmp).filePath("inconsistent-report.json");putNew(b,QJsonDocument(broken).toJson());bool denied=false;try{readEvidence(b);}catch(...){denied=true;}assertTest(denied,"inconsistent control is not endorsed");
    auto reversed=contrast;reversed["confidenceInterval"]=QJsonArray{.5,-.2};auto invalid=slice;invalid["contrasts"]=QJsonArray{reversed};auto badQ=q;badQ["overall"]=invalid;auto bad=report;bad["quality"]=badQ;
    auto invalidPath=QDir(tmp).filePath("bad-bounds.json");putNew(invalidPath,QJsonDocument(bad).toJson());denied=false;try{readEvidence(invalidPath);}catch(...){denied=true;}assertTest(denied,"reversed interval refused");
}
