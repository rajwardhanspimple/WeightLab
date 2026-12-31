void verifyKimiBudgetView(QApplication&app,const QString&proof){
    auto r=verifyKimiBudgetSyntheticMath();bool ok=false;QTimer::singleShot(100,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;d->resize(380,256);app.processEvents();QScrollArea*sc=nullptr;for(auto*q:d->findChildren<QScrollArea*>())if(q->accessibleName()=="Source budget scroll viewport")sc=q;QComboBox*map=nullptr;QSpinBox*coord=nullptr;QWidget*plot=nullptr;QPushButton*copy=nullptr;QLabel*metric=nullptr;
        for(auto*w:d->findChildren<QComboBox*>())if(w->accessibleName()=="Prespecified source coordinate map")map=w;
        for(auto*w:d->findChildren<QSpinBox*>())if(w->accessibleName()=="Exact compared source residual coordinate")coord=w;
        for(auto*w:d->findChildren<QWidget*>())if(w->accessibleName()=="Paired full and budget source coordinate envelopes")plot=w;
        for(auto*w:d->findChildren<QPushButton*>())if(w->accessibleName()=="Copy complete smaller budget comparison")copy=w;
        for(auto*w:d->findChildren<QLabel*>())if(w->accessibleName()=="Budget error relative only to its full source wrapper")metric=w;
        if(sc&&map&&coord&&plot&&copy&&metric){const auto plotRect=QRect(plot->mapTo(sc->viewport(),{}),plot->size());map->setCurrentIndex(1);coord->setValue(0);QKeyEvent right(QEvent::KeyPress,Qt::Key_Right,Qt::NoModifier);app.sendEvent(plot,&right);copy->click();ok=sc->viewport()->rect().contains(plotRect)&&coord->value()==1&&metric->text().contains("relative L2 0")&&plot->accessibleDescription().contains("Selected index 1")&&QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object()==r&&d->grab().save(QDir(proof).filePath("kimi-budget-synthetic.png"));}d->reject();
    });showKimiBudgetResults(r);assertTest(ok,"Actual budget map selection, paired chart coordinate, exact synthetic restriction metric and clipboard");
}
