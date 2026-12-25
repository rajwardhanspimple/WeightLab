void MainWindow::chooseReindex(bool routerOnly){
    if(!model_||!binding_||model_->stale||binding_->count<2)return;
    const Binding binding=*binding_;const auto target=model_->path;
    QDialog select(this);select.setWindowTitle(routerOnly?"Router Lab · choose traffic redirect":"Router Lab · choose slot pair");select.setAccessibleName("Choose routed slot pair");
    auto*lay=new QVBoxLayout(&select);lay->setContentsMargins(20,16,20,16);
    lay->addWidget(label("ROUTER LAB   /   COORDINATE EDIT","eyebrow"));lay->addWidget(label(routerOnly?"Redirect traffic between two fixed experts":"Exchange two routed slots","hero"));
    auto*intro=label(QString(routerOnly?"Layer %1 · %2 experts. Swap TWO ROUTER ROWS ONLY. Expert weights stay in place. This intentionally changes the expert function used for affected inputs; it can worsen the model.":"Layer %1 · %2 experts. Move the two expert payloads and the matching two router rows together in a new checkpoint.").arg(binding.layer).arg(binding.count));intro->setWordWrap(true);lay->addWidget(intro);
    auto*row=new QHBoxLayout;QSpinBox*a=new QSpinBox,*b=new QSpinBox;
    for(auto*box:{a,b})box->setRange(0,binding.count-1);
    a->setAccessibleName("First routed slot");b->setAccessibleName("Second routed slot");
    a->setValue(0);b->setValue(1);row->addWidget(label("Slot A"));row->addWidget(a);row->addWidget(label("⇄"));row->addWidget(label("Slot B"));row->addWidget(b);lay->addLayout(row);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Cancel);auto*review=buttons->addButton(routerOnly?"Review routing policy…":"Review exchange…",QDialogButtonBox::AcceptRole);
    auto gate=[=]{review->setEnabled(a->value()!=b->value());};connect(a,QOverload<int>::of(&QSpinBox::valueChanged),&select,[=](int){gate();});connect(b,QOverload<int>::of(&QSpinBox::valueChanged),&select,[=](int){gate();});
    connect(buttons,&QDialogButtonBox::accepted,&select,&QDialog::accept);connect(buttons,&QDialogButtonBox::rejected,&select,&QDialog::reject);lay->addWidget(buttons);select.resize(510,235);
    if(select.exec()!=QDialog::Accepted)return;
    int first=a->value(),second=b->value();auto plan=std::make_shared<ReindexPlan>();
    runJob("Reviewing routed coordinates…",[=](const Progress&pg){*plan=reindexSlots(target,binding,first,second,{},{},pg,routerOnly);},[=](const QString&error){
        if(!error.isEmpty()){fail(error,false);return;}
        QDialog confirm(this);confirm.setWindowTitle(routerOnly?"Review router-only redirect":"Review router and expert exchange");auto*layout=new QVBoxLayout(&confirm);
        layout->addWidget(label(routerOnly?"ROUTER LAB   /   POLICY CHANGE":"ROUTER LAB   /   COORDINATE EXCHANGE","eyebrow"));layout->addWidget(label(QString("Slots %1 ⇄ %2").arg(first).arg(second),"hero"));
        auto*explain=label(QString("%1 byte ranges · %2 planned · %3 protected. %4").arg(plan->edits.size()).arg(humanBytes(plan->planned),humanBytes(plan->protectedBytes),routerOnly?"Only the two router rows move. All expert weights stay fixed. Different outputs are expected; quality is unknown.":"Both expert payloads and both router rows move. Slot-ID ties may change outputs; no quality guarantee."),"small");explain->setWordWrap(true);layout->addWidget(explain);
        if(routerOnly){layout->addWidget(label("Fixed input diagnostics · not observed token traffic","section"));auto*rows=new QTableWidget(plan->audition.size(),3);rows->setAccessibleName("Router diagnostic selected slots");rows->setHorizontalHeaderLabels({"Probe","Current top-k slots","Projected top-k slots"});rows->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);rows->verticalHeader()->hide();rows->setEditTriggers(QAbstractItemView::NoEditTriggers);
          auto ids=[](const QJsonObject&o){QStringList v;for(const auto&it:o["topK"].toArray())v<<QString::number(it.toObject()["slot"].toInt());return v.join(", ")+(o["boundaryTie"].toBool()?" · tied":"");};int i=0;
          for(const auto&row:plan->audition){auto v=row.toObject();QStringList cells{v["probe"].toString(),ids(v["before"].toObject()),ids(v["projectedAfter"].toObject())};for(int j=0;j<3;j++){auto*item=new QTableWidgetItem(cells[j]);item->setToolTip(cells[j]);rows->setItem(i,j,item);}++i;}layout->addWidget(rows);}
        QCheckBox*copyUntouchedBox=nullptr;
        if(plan->sharded){
            copyUntouchedBox=new QCheckBox("Copy untouched shards independently (avoid hard links to source files)");
            copyUntouchedBox->setObjectName("copyUntouchedShards");
            copyUntouchedBox->setToolTip("When unchecked, untouched shards are hard-linked to the source checkpoint; external in-place edits to linked output shards will also mutate the source files.");
            layout->addWidget(copyUntouchedBox);
        }
        auto*actions=new QDialogButtonBox(QDialogButtonBox::Cancel);actions->addButton("Stage new checkpoint…",QDialogButtonBox::AcceptRole);auto*copy=actions->addButton("Copy plan JSON",QDialogButtonBox::ActionRole);layout->addWidget(actions);
        connect(copy,&QPushButton::clicked,&confirm,[=]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(plan->json()).toJson(QJsonDocument::Indented)));});connect(actions,&QDialogButtonBox::accepted,&confirm,&QDialog::accept);connect(actions,&QDialogButtonBox::rejected,&confirm,&QDialog::reject);
        confirm.resize(640,routerOnly?390:230);if(confirm.exec()!=QDialog::Accepted)return;
        const bool copyUntouched=copyUntouchedBox&&copyUntouchedBox->isChecked();
        QString out;
        if(plan->sharded){
            const QFileInfo targetInfo(target);
            const QString defaultDir=QDir(targetInfo.dir().absolutePath()).filePath(targetInfo.dir().dirName()+QString("-slots-%1-%2").arg(first).arg(second));
            out=QFileDialog::getSaveFileName(this,"Save new sharded checkpoint directory",defaultDir,"All files (*)",nullptr,QFileDialog::DontConfirmOverwrite);
        }else{
            out=QFileDialog::getSaveFileName(this,"Save reindexed checkpoint",QFileInfo(target).completeBaseName()+QString("-slots-%1-%2.safetensors").arg(first).arg(second),"SafeTensors (*.safetensors)",nullptr,QFileDialog::DontConfirmOverwrite);
        }
        if(out.isEmpty())return;
        auto result=std::make_shared<ReindexPlan>();
        runJob("Staging routed coordinate exchange…",[=](const Progress&pg){*result=reindexSlots(target,binding,first,second,out,plan->review,pg,routerOnly,copyUntouched);},[=](const QString&problem){
            if(!problem.isEmpty()){fail(problem,false);return;}
            footer_->setText(routerOnly?"Verified new checkpoint · routing policy changed · expert weights unchanged":"Verified new checkpoint · router and experts exchanged · original unchanged");
            const QJsonObject receiptJson=result->json();
            QString primaryText=QString(result->sharded?"New checkpoint directory: ":"New file: ")+result->output+"\nSHA-256: "+result->outputSha;
            if(receiptJson.contains("hardLinkNotice"))primaryText+="\n\nNotice: "+receiptJson["hardLinkNotice"].toString();
            QMessageBox done(QMessageBox::Information,routerOnly?"Router-only redirect verified":"Router exchange verified",primaryText,QMessageBox::Ok,this);
            done.setInformativeText("The original binding still identifies the original checkpoint. The updated binding identifies this output, not its quality.");
            done.setDetailedText(QString::fromUtf8(QJsonDocument(receiptJson).toJson()));auto*updated=done.addButton("Copy updated binding JSON",QMessageBox::ActionRole);
            done.exec();if(done.clickedButton()==updated){auto o=binding.source;o["sha256"]=result->outputSha;QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(o).toJson()));}
        });
    });
}
