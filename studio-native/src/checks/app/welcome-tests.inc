void verifyWelcomeWorkspace(QApplication&app,const QDir&fixtures,const QString&proof){
    const bool oldDialogMode=QCoreApplication::testAttribute(Qt::AA_DontUseNativeDialogs);QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs,true);
    MainWindow w;w.resize(912,512);w.show();app.processEvents();QScrollArea*scroll=nullptr;QPushButton*open=nullptr,*catalog=nullptr,*guide=nullptr,*evidence=nullptr,*scope=nullptr;
    for(auto*p:w.findChildren<QPushButton*>()){const auto n=p->accessibleName();if(n=="Welcome: open local model")open=p;if(n=="Welcome: browse index names only")catalog=p;if(n=="Welcome: browse offline guide")guide=p;if(n=="Welcome: open evaluation report")evidence=p;if(n=="Current file scope and available actions")scope=p;}
    for(auto*s:w.findChildren<QScrollArea*>())if(s->accessibleName()=="Welcome and source choices")scroll=s;
    assertTest(open&&catalog&&guide&&evidence&&scope&&scroll&&scroll->isVisible()&&!w.viewport()->isVisible()&&!w.model(),"Actual first-open workspace, no invented descriptor");
    auto scopeFits=[&]{app.processEvents();QStyleOptionButton o;o.initFrom(scope);o.text=scope->text();return scope->isVisible()&&scope->text()=="File scope"&&scope->style()->subElementRect(QStyle::SE_PushButtonContents,&o,scope).width()>=scope->fontMetrics().horizontalAdvance(scope->text())&&w.rect().contains(QRect(scope->mapTo(&w,{}),scope->size()));};
    assertTest(scopeFits(),"Readable File scope text in narrow empty welcome");assertTest(scroll->viewport()->rect().contains(QRect(open->mapTo(scroll->viewport(),{}),open->size()))&&w.grab().save(QDir(proof).filePath("welcome-compact-start.png")),"Visible primary source action before scrolling at 912×512");
    for(auto*b:{open,catalog,guide,evidence}){scroll->ensureWidgetVisible(b,2,2);app.processEvents();assertTest(scroll->viewport()->rect().contains(QRect(b->mapTo(scroll->viewport(),{}),b->size())),"Every native welcome action reachable by scrolling");}
    // Drive the real modal widgets with bounded polling, not a single fragile
    // timer tick that might run before a platform file chooser becomes active.
    auto modal=[&](QPushButton*button,const std::function<bool(QDialog*)>&action){
        bool handled=false;QTimer probe;QElapsedTimer elapsed;elapsed.start();probe.setInterval(25);
        QObject::connect(&probe,&QTimer::timeout,&w,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;if(elapsed.elapsed()>5000){d->reject();return;}if(!handled&&action(d))handled=true;});
        probe.start();button->click();probe.stop();return handled;
    };
    qInfo()<<"Welcome: actual guide";
    bool actualGuide=modal(guide,[](QDialog*d){if(d->accessibleName()!="Offline workflow guide")return false;d->reject();return true;});assertTest(actualGuide&&!w.model(),"Welcome opens actual offline guide without running a command");
    qInfo()<<"Welcome: actual index cancel";
    bool actualCatalog=modal(catalog,[](QDialog*d){auto*f=qobject_cast<QFileDialog*>(d);if(!f||!f->windowTitle().contains("index",Qt::CaseInsensitive))return false;f->reject();return true;});assertTest(actualCatalog&&!w.model(),"Welcome index-only picker can be canceled without a source");
    qInfo()<<"Welcome: actual report cancel";
    bool actualEvidence=modal(evidence,[](QDialog*d){auto*f=qobject_cast<QFileDialog*>(d);if(!f||!f->windowTitle().contains("report",Qt::CaseInsensitive))return false;f->reject();return true;});assertTest(actualEvidence&&!w.model(),"Welcome evaluation picker can be canceled without a source");
    qInfo()<<"Welcome: actual local model chooser";
    scroll->ensureWidgetVisible(open,2,2);bool actualOpen=modal(open,[&](QDialog*d){auto*f=qobject_cast<QFileDialog*>(d);if(!f)return false;const auto path=fixtures.absoluteFilePath("small.safetensors");auto*edit=f->findChild<QLineEdit*>("fileNameEdit");auto*box=f->findChild<QDialogButtonBox*>();if(!QFileInfo::exists(path)||!edit||!box||!box->button(QDialogButtonBox::Open))return false;const QFileInfo target(path);f->setDirectory(target.absolutePath());edit->setText(target.fileName());edit->setFocus();if(f->selectedFiles().value(0)!=target.absoluteFilePath())return false;QTimer::singleShot(100,f,[box]{auto*go=box->button(QDialogButtonBox::Open);if(!go->isEnabled())return;const QPointF pos=go->rect().center();QMouseEvent down(QEvent::MouseButtonPress,pos,Qt::LeftButton,Qt::LeftButton,Qt::NoModifier),up(QEvent::MouseButtonRelease,pos,Qt::LeftButton,Qt::NoButton,Qt::NoModifier);QApplication::sendEvent(go,&down);QApplication::sendEvent(go,&up);});return true;});QElapsedTimer timer;timer.start();while(!w.model()&&timer.elapsed()<7000){app.processEvents(QEventLoop::AllEvents,50);QThread::msleep(8);}
    qInfo()<<"Welcome: actual model state"<<actualOpen<<bool(w.model());
    assertTest(actualOpen&&w.model()&&w.viewport()->isVisible()&&!scroll->isVisible()&&scopeFits(),"Actual welcome open transitions to the genuine narrow atlas with readable scope");
    w.resize(1440,910);app.processEvents();assertTest(scopeFits(),"Readable File scope text after returning to wide model workspace");assertTest(w.grab().save(QDir(proof).filePath("welcome-open-real-fixture.png")),"Native welcome-to-atlas proof");QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs,oldDialogMode);
}
