// From an empty workspace, use the real palette, modal, selectors, and clipboard.
void verifyWorkflowGuide(QApplication&app,const QString&proof){
    MainWindow w;w.resize(884,460);w.show();QPushButton*open=nullptr;for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Open Studio actions")open=b;
    assertTest(open!=nullptr,"Offline guide action entry");QTimer poll;poll.setInterval(25);QEventLoop wait;int step=0;bool ok=false;QElapsedTimer elapsed;elapsed.start();
    QObject::connect(&poll,&QTimer::timeout,&wait,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(elapsed.elapsed()>8000){if(d)d->reject();wait.quit();return;}
        if(!d){if(step==2)wait.quit();return;}
        if(!step&&d->accessibleName()=="Search Studio actions"){auto*q=d->findChild<QLineEdit*>();q->setText("Browse offline workflow guide");step=1;QKeyEvent e(QEvent::KeyPress,Qt::Key_Return,Qt::NoModifier);app.sendEvent(q,&e);return;}
        if(step!=1||d->accessibleName()!="Offline workflow guide")return;
        QComboBox*category=nullptr,*select=nullptr;QLabel*effect=nullptr,*limits=nullptr;QPushButton*copy=nullptr;for(auto*c:d->findChildren<QComboBox*>()){if(c->accessibleName()=="Workflow category")category=c;if(c->accessibleName()=="Workflow selection")select=c;}for(auto*l:d->findChildren<QLabel*>()){if(l->accessibleName()=="Workflow effect")effect=l;if(l->accessibleName()=="Workflow limits")limits=l;}for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Copy command template")copy=b;
        auto dir=workflowDirectory();auto rows=dir["workflows"].toArray();ok=category&&select&&effect&&limits&&copy&&select->count()==rows.size()&&category->count()==dir["categories"].toObject().size()+1&&!w.model();
        QSet<QString> visited;for(int j=1;ok&&j<category->count();j++){category->setCurrentIndex(j);for(int i=0;ok&&i<select->count();i++){select->setCurrentIndex(i);auto r=rows[select->currentData().toInt()].toObject();copy->click();ok=r["category"].toString()==category->currentData().toString()&&limits->text().contains(r["limits"].toString())&&effect->text()==category->currentText().toUpper()&&app.clipboard()->text()=="weightlab-studio "+r["command"].toString()+" "+r["arguments"].toString();visited.insert(r["command"].toString());}}
        QPushButton*reader=nullptr;for(auto*b:d->findChildren<QPushButton*>())if(b->accessibleName()=="Read packaged workflow guide")reader=b;
        ok=ok&&reader;if(ok&&reader->isEnabled()){
            category->setCurrentIndex(category->findData("fresh"));select->setCurrentIndex(select->findText("Compare four token conditions"));bool pageOK=false;
            QTimer::singleShot(0,&app,[&]{auto*page=qobject_cast<QDialog*>(app.activeModalWidget());if(!page||page->accessibleName()!="Packaged local guide")return;
                auto*body=page->findChild<QTextBrowser*>();QPushButton*back=nullptr;for(auto*b:page->findChildren<QPushButton*>())if(b->text()=="Back")back=b;
                auto readable=[&](bool json){bool text=false,link=false;for(auto block=body->document()->begin();block!=body->document()->end();block=block.next())for(auto it=block.begin();!it.atEnd();++it){auto f=it.fragment();if(!f.isValid()||f.text().trimmed().isEmpty())continue;const auto fmt=f.charFormat();const bool a=fmt.isAnchor()&&!fmt.anchorHref().isEmpty();text=text||!a;link=link||a;if(fmt.foreground().color()!=QColor(a?"#70e7d3":"#e2eaf6"))return false;}return text&&(json?!link:link);};
                bool b=body&&back&&!back->isEnabled()&&body->toPlainText().contains("Four full-model conditions")&&readable(false);QPoint hit(-1,-1);
                if(b){auto*bar=body->verticalScrollBar();for(int pos=0;b&&hit.x()<0;pos+=qMax(1,body->viewport()->height()/2)){
                    int point=qMin(bar->maximum(),pos);bar->setValue(point);body->viewport()->repaint();
                    for(int y=2;y<body->viewport()->height()-2&&hit.x()<0;y+=3)for(int x=2;x<body->viewport()->width()-2;x+=3)if(body->anchorAt(QPoint(x,y))=="QA-TOKEN-CONDITIONS.json"){hit=QPoint(x,y);break;}
                    if(point==bar->maximum())break;}}
                if(b&&hit.x()>=0){auto*area=body->viewport();auto gp=area->mapToGlobal(hit);QMouseEvent down(QEvent::MouseButtonPress,hit,gp,Qt::LeftButton,Qt::LeftButton,Qt::NoModifier),up(QEvent::MouseButtonRelease,hit,gp,Qt::LeftButton,Qt::NoButton,Qt::NoModifier);app.sendEvent(area,&down);app.sendEvent(area,&up);
                    QJsonParseError err;auto json=QJsonDocument::fromJson(body->toPlainText().toUtf8(),&err);b=back->isEnabled()&&readable(true)&&err.error==QJsonParseError::NoError&&json.isObject()&&page->grab().save(QDir(proof).filePath("51-packaged-receipt-reader.png"));if(b){back->click();b=!back->isEnabled()&&body->toPlainText().contains("Four full-model conditions");}}
                else {b=false;}
                pageOK=b;page->reject();});reader->click();ok=ok&&pageOK;
        }
        category->setCurrentIndex(category->findData("write"));int pick=select->findText("Stage a reviewed router redirect");select->setCurrentIndex(pick);
        ok=ok&&pick>=0&&visited.size()==rows.size()&&copy->isVisible()&&d->rect().contains(QRect(copy->mapTo(d,QPoint()),copy->size()))&&d->grab().save(QDir(proof).filePath("50-offline-workflow-guide.png"));step=2;d->reject();
    });poll.start();QTimer::singleShot(0,open,&QAbstractButton::click);wait.exec();assertTest(ok&&step==2&&!w.model(),"Every actual guide choice describes its effect, copies the correct template and leaves the empty workspace unchanged");
}
