// Synthetic controlled logits, not model traffic. Test exact deterministic ties and
// distinguish a newly selected expert from a changed probability on a retained expert.
void verifyRouterBias(QApplication&app,const QString&proof){
    QVector<double> scores(32,-5.);scores[0]=-1.;for(int i=1;i<=8;i++)scores[i]=1.;FixedRank r;auto add=fixedBiasEvidence(scores,2.,r);
    assertTest(add["naturalRank"].isNull()&&add["adjustedRank"]==1&&add["eighthRivalSlot"]==8&&add["offsetToTieEighthRival"]==2&&r.ids.first()==0&&r.ids.last()==7,"exact cutoff equality accepts lowest ID and displaces a real rival");
    auto less=fixedBiasEvidence(scores,std::nextafter(2.,0.),r);assertTest(less["adjustedRank"].isNull()&&!less["mixtureChanged"].toBool(),"below tie must remain absent and entire mixture untouched");
    scores[0]=3.;auto lower=fixedBiasEvidence(scores,-3.,r);auto inside=fixedBiasEvidence(scores,2.,r);auto zero=fixedBiasEvidence(scores,0.,r);
    assertTest(lower["adjustedRank"].isNull()&&lower["membershipChanged"].toBool()&&!inside["membershipChanged"].toBool()&&inside["mixtureChanged"].toBool()&&inside["adjustedEffectiveWeight"].toDouble()>inside["naturalEffectiveWeight"].toDouble()&&!zero["mixtureChanged"].toBool(),"exit, same rank changed mixture, and zero offset identity");
    for(const auto&s:{QString("NaN"),QString("-9"),QString("8.0001"),QString("unbounded")}){bool refused=false;try{(void)checkedRouterBias(s);}catch(const Error&){refused=true;}assertTest(refused,"invalid offset refused");}
    QJsonArray cases;int i=0;for(auto x:{add,inside}){x["inputId"]=19+i;x["targetId"]=20+i;x["mixtureChangedInPrefix"]=true;x["fixedOffsetMinusNaturalDonorNLL"]=i?.25:-.125;cases<<x;++i;}
    QJsonObject fixture{{"schema","weightlab.granite-fixed-router-study/1"},{"identityRecomputed",true},{"fixedOffset",2.},{"positions",cases},{"arms",QJsonArray{QJsonObject{{"arm","original"}},QJsonObject{{"arm","copied-identity"}},QJsonObject{{"arm","natural-donor"}},QJsonObject{{"arm","fixed-offset-donor"}}}}};
    bool passed=false;QTimer::singleShot(0,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;auto*pos=d->findChild<QComboBox*>();QLabel*status=nullptr,*nll=nullptr;QPushButton*copy=nullptr;
        for(auto*l:d->findChildren<QLabel*>()){if(l->accessibleName()=="Observed router offset result")status=l;if(l->accessibleName()=="Fixed versus natural donor target NLL")nll=l;}for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Copy study JSON")copy=b;
        if(pos&&status&&nll&&copy){bool entered=status->text().contains("entered");pos->setCurrentIndex(1);copy->click();passed=entered&&status->text().contains("stayed in")&&nll->text().contains("0.25")&&QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object()==fixture&&d->grab().save(QDir(proof).filePath("48-fixed-router-study.png"));}d->reject();});showRouterBiasStudy(fixture);assertTest(passed,"real router study view, selected retained slot, signed NLL and copy");
}
