// Drive the real save, refusal, and retry through the native editor.
void verifyBinaryRetry(const Model&m,int index,const QString&dir){
    MainWindow window;
    window.show();
    assertTest(window.openModel(m.path,false),"open binary retry fixture");
    window.selectTensor(index);
    QPushButton*binary=nullptr;
    for(auto*b:window.findChildren<QPushButton*>())if(b->text()=="Binary")binary=b;
    assertTest(binary,"binary editor entry point");

    const U64 start=m.tensors[index].bytes>8?8:0;
    const auto prior=binaryPageBytes(m,index,start);
    auto expected=readBytes(m.path);
    expected[int(m.tensors[index].offset+start)]=char(prior.at(0)^128);
    const QString occupied=QDir(dir).absoluteFilePath("occupied.safetensors");
    const QString output=QDir(dir).absoluteFilePath("retried.safetensors");
    const bool nativeDisabled=QApplication::testAttribute(Qt::AA_DontUseNativeDialogs);
    QApplication::setAttribute(Qt::AA_DontUseNativeDialogs,true);
    int stage=0;
    bool restored=false;
    QEventLoop loop;
    QElapsedTimer elapsed;
    elapsed.start();
    auto advance=[&]{
        auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if(elapsed.elapsed()>10000){
            if(d)d->done(QDialog::Rejected);
            else loop.quit();
            return;
        }
        if(!d)return;
        if(auto*file=qobject_cast<QFileDialog*>(d)){
            if(stage!=1 && stage!=4)return;
            const QFileInfo selected(stage==1?occupied:output);
            file->setDirectory(selected.absolutePath());
            file->selectFile(selected.fileName());
            if(auto*edit=file->findChild<QLineEdit*>("fileNameEdit"))edit->setText(selected.fileName());
            if(stage==1)QObject::connect(file,&QDialog::accepted,file,[&]{
                QFile competitor(occupied);
                competitor.open(QIODevice::WriteOnly|QIODevice::NewOnly);
            });
            ++stage;
            QMetaObject::invokeMethod(file,"accept",Qt::QueuedConnection);
        }else if(auto*message=qobject_cast<QMessageBox*>(d)){
            if(stage!=2 && stage!=5)return;
            ++stage;
            message->accept();
            if(stage==6)loop.quit();
        }else if(d->windowTitle().startsWith("Binary stack")){
            QWidget*plates=nullptr;
            QPushButton*save=nullptr;
            for(auto*w:d->findChildren<QWidget*>())if(w->accessibleName().startsWith("Binary tensor page"))plates=w;
            for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Save copy…")save=b;
            if(!plates||!save){d->reject();return;}
            if(stage==0){
                if(start)for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Next")b->click();
                QKeyEvent flip(QEvent::KeyPress,Qt::Key_Space,Qt::NoModifier);
                QApplication::sendEvent(plates,&flip);
            }else if(stage==3)restored=save->isEnabled();
            else return;
            ++stage;
            if(save->isEnabled())QTimer::singleShot(0,save,&QPushButton::click);
            else d->reject();
        }
    };
    QTimer timer;
    timer.setInterval(20);
    QObject::connect(&timer,&QTimer::timeout,&window,advance);
    timer.start();
    QTimer::singleShot(0,binary,&QPushButton::click);
    loop.exec();
    timer.stop();
    QApplication::setAttribute(Qt::AA_DontUseNativeDialogs,nativeDisabled);
    assertTest(stage==6,QString("Binary save retry stopped at dialog stage %1").arg(stage));
    assertTest(restored,"Failed binary save must restore the edited page");
    assertTest(QFileInfo(occupied).size()==0 && readBytes(output)==expected,"Retry must preserve the occupied destination and write exactly the edited bit");
}
