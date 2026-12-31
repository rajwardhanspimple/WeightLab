void verifyActionPicker(MainWindow&w,const QString&filter,const QString&expected,bool ready,bool launch,const QString&proof={}){
    QPushButton*action=nullptr;for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Open Studio actions")action=b;assertTest(action&&action->isVisible()&&action->shortcut()==QKeySequence("Ctrl+K"),"visible action picker with keyboard shortcut");
    bool matched=false;QTimer::singleShot(0,&w,[&]{auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;auto*q=d->findChild<QLineEdit*>();auto*l=d->findChild<QListWidget*>();auto*buttons=d->findChild<QDialogButtonBox*>();if(!q||!l||!buttons){d->reject();return;}
        q->setText(filter);QAbstractButton*run=nullptr;for(auto*b:buttons->buttons())if(buttons->buttonRole(b)==QDialogButtonBox::AcceptRole)run=b;
        QLabel*reason=nullptr;for(auto*label:d->findChildren<QLabel*>())if(label->accessibleName()=="Selected action requirement")reason=label;
        matched=l->count()==1&&l->currentItem()&&l->currentItem()->text().contains(expected)&&run&&run->isEnabled()==ready&&reason&&(ready||reason->text().startsWith("Unavailable"));
        if(!proof.isEmpty())matched=matched&&d->grab().save(QDir(proof).filePath("27-native-action-picker.png"));
        if(matched&&launch&&ready)run->click();else d->reject();});action->click();assertTest(matched,"filtered action/request prerequisite: "+filter);
}

void verifyPickerKeys(MainWindow&w){
    bool keys=false;auto*btn=static_cast<QPushButton*>(nullptr);for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Open Studio actions")btn=b;assertTest(btn,"actions button exists");
    QTimer::singleShot(0,&w,[&]{auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;auto*q=d->findChild<QLineEdit*>();auto*l=d->findChild<QListWidget*>();if(!q||!l){d->reject();return;}
        auto key=[&](int value,const QString&t={}){QKeyEvent press(QEvent::KeyPress,value,Qt::NoModifier,t);QApplication::sendEvent(q,&press);QKeyEvent release(QEvent::KeyRelease,value,Qt::NoModifier,t);QApplication::sendEvent(q,&release);};
        for(QChar c:QString("atlas"))key(c.toUpper().unicode(),QString(c));
        bool start=l->count()>=3&&l->currentRow()==0;key(Qt::Key_Down);key(Qt::Key_Down);key(Qt::Key_Up);key(Qt::Key_Down);
        keys=start&&l->currentRow()==2&&l->currentItem()->text().contains("Exploded")&&q->text()=="atlas"&&d->focusWidget()==q;
        if(keys)key(Qt::Key_Return);else d->reject();});btn->click();assertTest(keys&&w.viewport()->viewMode()==ViewMode::Exploded,"actual filter keys change rows, retain search focus and Enter triggers action");
}
