void verifyKimiLatentView(QApplication&app,const QString&proof){
    const auto receipt=kimiLatentSyntheticControl();assertTest(receipt["synthetic"]==true&&receipt["canStage"]==false&&receipt["probes"].toArray().size()==4,"Native SiTU mathematical and unavailable-exponent controls");
    bool checked=false;QTimer::singleShot(100,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;QComboBox*inputs=nullptr,*stage=nullptr;QSpinBox*coordinate=nullptr;QWidget*plot=nullptr;QPushButton*copy=nullptr;
        for(auto*w:d->findChildren<QComboBox*>()){if(w->accessibleName()=="Kimi latent diagnostic vector")inputs=w;else if(w->accessibleName()=="Kimi latent calculation stage")stage=w;}
        for(auto*w:d->findChildren<QSpinBox*>())if(w->accessibleName()=="Exact latent stage coordinate")coordinate=w;
        for(auto*w:d->findChildren<QWidget*>())if(w->accessibleName()=="SiTU stage coordinate field")plot=w;
        for(auto*w:d->findChildren<QPushButton*>())if(w->accessibleName()=="Copy complete Kimi latent diagnostic receipt")copy=w;
        if(!inputs||!stage||!coordinate||!plot||!copy){d->reject();return;}
        inputs->setCurrentIndex(1);stage->setCurrentIndex(3);coordinate->setValue(0);QKeyEvent right(QEvent::KeyPress,Qt::Key_Right,Qt::NoModifier);app.sendEvent(plot,&right);copy->click();const auto j=QJsonDocument::fromJson(QApplication::clipboard()->text().toUtf8()).object();
        checked=coordinate->value()==1&&j==receipt&&plot->accessibleDescription().contains("Selected coordinate 1")&&d->grab().save(QDir(proof).filePath("kimi-latent-situ-synthetic.png"));d->reject();
    });showKimiLatentResults(receipt);assertTest(checked,"Real SiTU stage keyboard, exact coordinate and complete clipboard");
}
