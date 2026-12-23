void MainWindow::chooseReindex(){
    if(!model_||!binding_||model_->stale||binding_->count<2)return;
    const Binding binding=*binding_;const auto target=model_->path;
    QDialog select(this);select.setWindowTitle("Router Lab · choose slot pair");select.setAccessibleName("Choose routed slot pair");
    auto*lay=new QVBoxLayout(&select);lay->setContentsMargins(20,16,20,16);
    lay->addWidget(label("ROUTER LAB   /   COORDINATE EDIT","eyebrow"));lay->addWidget(label("Exchange two routed slots","hero"));
    auto*intro=label(QString("Layer %1 · %2 experts. Move the two expert payloads and the matching two router rows together in a new checkpoint.").arg(binding.layer).arg(binding.count));intro->setWordWrap(true);lay->addWidget(intro);
    auto*row=new QHBoxLayout;QSpinBox*a=new QSpinBox,*b=new QSpinBox;
    for(auto*box:{a,b})box->setRange(0,binding.count-1);
    a->setAccessibleName("First routed slot");b->setAccessibleName("Second routed slot");
    a->setValue(0);b->setValue(1);row->addWidget(label("Slot A"));row->addWidget(a);row->addWidget(label("⇄"));row->addWidget(label("Slot B"));row->addWidget(b);lay->addLayout(row);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Cancel);auto*review=buttons->addButton("Review exchange…",QDialogButtonBox::AcceptRole);
    auto gate=[=]{review->setEnabled(a->value()!=b->value());};connect(a,QOverload<int>::of(&QSpinBox::valueChanged),&select,[=](int){gate();});connect(b,QOverload<int>::of(&QSpinBox::valueChanged),&select,[=](int){gate();});
    connect(buttons,&QDialogButtonBox::accepted,&select,&QDialog::accept);connect(buttons,&QDialogButtonBox::rejected,&select,&QDialog::reject);lay->addWidget(buttons);select.resize(510,235);
    if(select.exec()!=QDialog::Accepted)return;
    int first=a->value(),second=b->value();auto plan=std::make_shared<ReindexPlan>();
    runJob("Reviewing routed coordinates…",[=](const Progress&pg){*plan=reindexSlots(target,binding,first,second,{},{},pg);},[=](const QString&error){
        if(!error.isEmpty()){fail(error,false);return;}
        QMessageBox confirm(QMessageBox::Question,"Review router and expert exchange",QString("Swap routed slots %1 ⇄ %2 in a new checkpoint?").arg(first).arg(second),QMessageBox::Cancel,this);
        confirm.setInformativeText(QString("%1 byte ranges · %2 planned · %3 protected. Both expert payloads and both router rows move. Top-k ties may select different experts when an engine tie-breaks by slot ID. No whole-model quality claim.").arg(plan->edits.size()).arg(humanBytes(plan->planned),humanBytes(plan->protectedBytes)));
        confirm.setDetailedText(QString::fromUtf8(QJsonDocument(plan->json()).toJson()));auto*save=confirm.addButton("Stage new checkpoint…",QMessageBox::AcceptRole);
        auto*copy=confirm.addButton("Copy plan JSON",QMessageBox::ActionRole);confirm.exec();
        if(confirm.clickedButton()==copy){QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(plan->json()).toJson()));return;}
        if(confirm.clickedButton()!=save)return;
        const auto out=QFileDialog::getSaveFileName(this,"Save reindexed checkpoint",QFileInfo(target).completeBaseName()+QString("-slots-%1-%2.safetensors").arg(first).arg(second),"SafeTensors (*.safetensors)",nullptr,QFileDialog::DontConfirmOverwrite);
        if(out.isEmpty())return;
        auto result=std::make_shared<ReindexPlan>();
        runJob("Staging routed coordinate exchange…",[=](const Progress&pg){*result=reindexSlots(target,binding,first,second,out,plan->review,pg);},[=](const QString&problem){
            if(!problem.isEmpty()){fail(problem,false);return;}
            footer_->setText("Verified new checkpoint · router and experts exchanged · original unchanged");
            QMessageBox done(QMessageBox::Information,"Router exchange verified","New file: "+result->output+"\nSHA-256: "+result->outputSha,QMessageBox::Ok,this);
            done.setInformativeText("The original binding still identifies the original checkpoint. The updated binding identifies this output, not its quality.");
            done.setDetailedText(QString::fromUtf8(QJsonDocument(result->json()).toJson()));auto*updated=done.addButton("Copy updated binding JSON",QMessageBox::ActionRole);
            done.exec();if(done.clickedButton()==updated){auto o=binding.source;o["sha256"]=result->outputSha;QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(o).toJson()));}
        });
    });
}
