void verifyKimiResidualView(QApplication&app,const QString&proof){
    const auto receipt=verifyKimiResidualSyntheticMath();bool checked=false;
    QTimer::singleShot(100,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;QComboBox*stage=nullptr;QSpinBox*coord=nullptr;QPushButton*copy=nullptr;QWidget*plot=nullptr;
        for(auto*w:d->findChildren<QComboBox*>())if(w->accessibleName()=="Kimi latent calculation stage")stage=w;
        for(auto*w:d->findChildren<QSpinBox*>())if(w->accessibleName()=="Exact latent stage coordinate")coord=w;
        for(auto*w:d->findChildren<QPushButton*>())if(w->accessibleName()=="Copy complete Kimi residual counterfactual receipt")copy=w;
        for(auto*w:d->findChildren<QWidget*>())if(w->accessibleName()=="Residual counterfactual stage coordinate field")plot=w;
        if(stage&&coord&&copy&&plot&&d->accessibleName()=="Kimi isolated unit-mix residual responses"){stage->setCurrentIndex(8);coord->setValue(0);QKeyEvent right(QEvent::KeyPress,Qt::Key_Right,Qt::NoModifier);app.sendEvent(plot,&right);copy->click();checked=coord->value()==1&&stage->currentText().contains("RMSNorm after unit mixture")&&QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object()==receipt&&d->grab().save(QDir(proof).filePath("kimi-unit-residual-synthetic.png"));}d->reject();
    });showKimiLatentResults(receipt);assertTest(checked,"Real native residual stage, post-mixture norm label, exact coordinate and clipboard");
}
