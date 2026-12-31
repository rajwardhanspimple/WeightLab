namespace {
struct KimiMixParents{QString v5,v4,e1;KimiLocalFiles original;bool valid()const{return !v5.isEmpty()&&!v4.isEmpty()&&!e1.isEmpty()&&original.valid();}};
KimiMixParents chooseKimiMixParents(QWidget*p,QString v5={}){
    KimiMixParents r;r.v5=v5.isEmpty()?QFileDialog::getOpenFileName(p,"Choose original declared Kimi v5 wrapper",{},"MOEX (*.moex)"):v5;if(r.v5.isEmpty())return r;r.v4=QFileDialog::getOpenFileName(p,"Choose original pinned Kimi v4 capsule",{},"MOEX (*.moex)");if(r.v4.isEmpty())return r;r.original=selectKimiLocalFiles(p,"Choose exact shared BF16 adapter range");if(!r.original.valid())return r;r.e1=QFileDialog::getOpenFileName(p,"Choose exact original L1/E1 six-plane range",{},"Local source range (*.bin)");return r;
}
bool chooseKimiMixCoefficients(QWidget*p,double&a,double&b){
    QDialog d(p);d.setWindowTitle("Caller-fixed latent coefficients");d.setAccessibleName("Kimi two-slot caller coefficient setup");auto*v=new QVBoxLayout(&d);v->setContentsMargins(10,8,10,8);v->setSpacing(6);auto*l=label("Choose E0 and E1 coefficients. Nonnegative; sum ≤ 8. No implicit normalization, learned routing or target edit.","small");l->setWordWrap(true);l->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);v->addWidget(l);auto*row=new QHBoxLayout;
    auto spin=[&](const QString&name){auto*b=new QDoubleSpinBox;b->setRange(0.,8.);b->setDecimals(6);b->setSingleStep(.25);b->setValue(.5);b->setAccessibleName(name);b->setPrefix(name.startsWith("E0")?"E0 ":"E1 ");b->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Fixed);row->addWidget(b,1);return b;};auto*x=spin("E0 coefficient"),*y=spin("E1 coefficient");v->addLayout(row);auto*sum=label("","small");v->addWidget(sum);auto*buttons=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);v->addWidget(buttons);auto update=[=]{double total=x->value()+y->value();sum->setText(QString("Coefficient sum: %1 · retained as entered").arg(total,0,'g',8));buttons->button(QDialogButtonBox::Ok)->setEnabled(total<=8.);};QObject::connect(x,QOverload<double>::of(&QDoubleSpinBox::valueChanged),&d,[=](double){update();});QObject::connect(y,QOverload<double>::of(&QDoubleSpinBox::valueChanged),&d,[=](double){update();});QObject::connect(buttons,&QDialogButtonBox::accepted,&d,&QDialog::accept);QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);update();const auto*s=QApplication::primaryScreen();const auto avail=s?s->availableGeometry().size():QSize(800,600);d.resize(qMin(380,avail.width()-20),qMin(200,avail.height()-44));if(d.exec()!=QDialog::Accepted)return false;a=x->value();b=y->value();return true;
}
}
void MainWindow::chooseKimiMixtureExport(){
    if(!model_||model_->stale||!model_->kimiResidualWrapper)return;
    const auto path=model_->path,expected=model_->manifestHash;const auto p=chooseKimiMixParents(this,path);if(!p.valid())return;auto dst=QFileDialog::getSaveFileName(this,"Save new two-slot MOEX v6 composition",{},"MOEX (*.moex)");if(dst.isEmpty())return;auto r=std::make_shared<QJsonObject>();
    runJob("Authenticating original parents and assembling v6…",[=](const Progress&pg){*r=exportKimiMixture(p.v5,p.v4,p.original.index,p.original.config,p.original.header,p.original.slice,p.e1,dst,pg,expected);},[=](QString e){if(!e.isEmpty()){fail(e,false);return;}showKimiWrapperReceipt(*r,this);});
}
void MainWindow::chooseKimiMixtureInspect(){
    if(!model_||model_->stale||!model_->kimiMixture)return;
    const auto path=model_->path,expected=model_->manifestHash;auto r=std::make_shared<QJsonObject>();runJob("Checking both expert pins and v6 stored identity…",[=](const Progress&pg){*r=inspectKimiMixture(path,pg);require((*r)["manifestSHA256"]==expected,"Opened composition changed; reopen");},[=](QString e){if(!e.isEmpty()){fail(e,false);return;}showKimiWrapperReceipt(*r,this);});
}
void MainWindow::chooseKimiMixtureReplay(){
    if(!model_||model_->stale||!model_->kimiMixture)return;
    const auto path=model_->path,expected=model_->manifestHash;const auto p=chooseKimiMixParents(this);if(!p.valid())return;auto r=std::make_shared<QJsonObject>();runJob("Replaying original adapter and both expert parents…",[=](const Progress&pg){*r=verifyKimiMixture(path,p.v5,p.v4,p.original.index,p.original.config,p.original.header,p.original.slice,p.e1,pg);require((*r)["manifestSHA256"]==expected,"Opened composition changed; reopen");},[=](QString e){if(!e.isEmpty()){fail(e,false);return;}showKimiWrapperReceipt(*r,this);});
}
void MainWindow::chooseKimiMixtureProbe(){
    if(!model_||model_->stale||!model_->kimiMixture)return;
    const auto path=model_->path,expected=model_->manifestHash;double a=0,b=0;if(!chooseKimiMixCoefficients(this,a,b))return;const int width=model_->archiveManifest["map"].toObject()["externalWidth"].toInt();QString inputs;if(!chooseKimiLatentInput(this,inputs,width,true))return;auto r=std::make_shared<QJsonObject>();runJob("Computing two independent SiTU latents and shared post-mix RMSNorm…",[=](const Progress&pg){*r=probeKimiMixture(path,a,b,inputs,expected,pg);},[=](QString e){if(!e.isEmpty()){fail(e,false);return;}showKimiLatentResults(*r,this);});
}
