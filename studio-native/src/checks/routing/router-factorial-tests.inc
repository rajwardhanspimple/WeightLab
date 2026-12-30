// The following invented scores exercise display signs and pair selection only.
void verifyRouterFactorialUi(QApplication&a,const QString&proof){
    const auto original=syntheticField();const auto old=original["arms"].toArray();QJsonArray arms,positions;
    const QStringList names{"original","identity","even-natural","odd-natural","original-offset","even-offset","odd-offset"};
    for(int i=0;i<7;i++){auto arm=old[(i==0||i==1||i==4)?0:(i==2||i==5)?2:3].toObject();arm["arm"]=names[i];arms<<arm;}
    auto delta=[](double x){return QJsonObject{{"deltaNLL",x},{"maxAbsLogitShift",std::abs(x)}};};
    for(int t=0;t<2;t++){auto map=[&](double x){return QJsonObject{{"foreignAtNaturalRouter",delta(x)},{"foreignAtOffsetRouter",delta(-x)},{"differenceInDifferencesNLL",-2*x}};};
        positions<<QJsonObject{{"position",t},{"targetId",11+t},{"router",QJsonObject{{"naturalRank",QJsonValue::Null},{"adjustedRank",8},{"naturalEffectiveWeight",0.0},{"adjustedEffectiveWeight",.053}}},{"routerOnly",delta(.25)},{"naturalExposureInPrefix",false},{"offsetExposureInPrefix",true},{"even",map(.5)},{"odd",map(.75)}};}
    QJsonObject r{{"schema","weightlab.foreign-router-factorial/1"},{"arms",arms},{"positions",positions},{"tokenIds",original["tokenIds"]},{"identityRecomputed",true},{"allUnexposedControlsExact",true},{"fixedL0Slot0ScoreOffset",1.25}};
    auto bad=original;bad["schema"]="weightlab.router-factorial-field/1";bad["allUnexposedControlsExact"]=true;bad["arms"]=QJsonArray{arms[4],arms[2]};bool failed=false;try{RouteField f(bad);}catch(const Error&){failed=true;}assertTest(failed,"route comparison refuses mismatched policy");
    bool detail=false,main=false;QWidget parent;parent.resize(884,460);parent.show();a.processEvents();
    QTimer::singleShot(0,&a,[&]{auto*d=qobject_cast<QDialog*>(a.activeModalWidget());if(!d)return;QComboBox*pos=nullptr,*parity=nullptr;QPushButton*field=nullptr,*copy=nullptr;
        for(auto*c:d->findChildren<QComboBox*>()){if(c->accessibleName()=="Factorial target")pos=c;if(c->accessibleName()=="Foreign coordinate parity")parity=c;}
        for(auto*b:d->findChildren<QPushButton*>()){if(b->text()=="Matched 3D")field=b;if(b->text()=="Copy JSON")copy=b;}
        if(pos&&parity&&field&&copy){pos->setCurrentIndex(1);parity->setFocus();QKeyEvent key(QEvent::KeyPress,Qt::Key_Down,Qt::NoModifier);a.sendEvent(parity,&key);bool signs=false;
            for(auto*v:d->findChildren<QLabel*>())if(v->accessibleName()=="Exact matched factorial effects")signs=v->text().contains("natural 0.75; offset -0.75")&&v->text().contains("-1.5");
            QTimer::singleShot(0,&a,[&]{auto*sub=qobject_cast<QDialog*>(a.activeModalWidget());if(!sub||sub==d)return;QPushButton*s=nullptr;for(auto*b:sub->findChildren<QPushButton*>())if(b->text()=="Copy selected route")s=b;if(s){s->click();auto tile=QJsonDocument::fromJson(a.clipboard()->text().toUtf8()).object();detail=tile["referenceCondition"]=="original-offset"&&tile["condition"]=="odd-offset"&&tile["inputPosition"]==1&&tile["routerMatched"]==true;}sub->reject();});field->click();copy->click();main=signs&&QJsonDocument::fromJson(a.clipboard()->text().toUtf8()).object()==r&&d->rect().contains(QRect(copy->mapTo(d,{}),copy->size()))&&d->grab().save(QDir(proof).filePath("60-matched-router-bench.png"));}
        d->reject();});showRouterFactorial(r,&parent);assertTest(detail&&main,"factorial signed contrasts and genuine selected-position matched 3D");
}
