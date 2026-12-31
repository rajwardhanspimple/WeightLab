void showInterchangeReceipt(const QJsonObject&r,QWidget*parent){
    QDialog d(parent);d.setWindowTitle("WeightLab · Expert interchange");auto*lay=new QVBoxLayout(&d);lay->setContentsMargins(14,12,14,12);
    lay->addWidget(label("PORTABLE EXPERT   /   VERIFIED COPY","eyebrow"));auto*title=label(r["direction"].toString(),"hero");title->setWordWrap(true);lay->addWidget(title);
    auto roles=r["dependencies"].toArray();auto*summary=label(QString("%1 verified dependencies  ·  %2 stored payload  ·  no numeric conversion").arg(roles.size()).arg(humanBytes(r["payloadBytes"].toString().toULongLong())),"badge");summary->setWordWrap(true);lay->addWidget(summary);
    auto*table=new QTableWidget(roles.size(),3);table->setAccessibleName("Verified portable expert dependencies");table->setHorizontalHeaderLabels({"Role","Stored dtype","Bytes"});table->verticalHeader()->hide();table->setEditTriggers(QAbstractItemView::NoEditTriggers);table->setSelectionBehavior(QAbstractItemView::SelectRows);table->horizontalHeader()->setSectionResizeMode(0,QHeaderView::Stretch);table->horizontalHeader()->setSectionResizeMode(1,QHeaderView::ResizeToContents);table->horizontalHeader()->setSectionResizeMode(2,QHeaderView::ResizeToContents);
    for(int i=0;i<roles.size();++i){auto v=roles[i].toObject();QStringList cells{v["role"].toString(),v["dtype"].toString(),v["bytes"].toString()};for(int j=0;j<cells.size();++j)table->setItem(i,j,new QTableWidgetItem(cells[j]));}lay->addWidget(table,1);
    auto*id=label("Original MOEX SHA-256: "+r["originalMoexSHA256"].toString(),"small");id->setTextInteractionFlags(Qt::TextSelectableByMouse);id->setWordWrap(true);lay->addWidget(id);
    auto*scope=label("This is one expert, not a checkpoint. Keep the embedded metadata to reconstruct the original archive. Copying tensors does not certify their origin or model quality.","small");scope->setWordWrap(true);lay->addWidget(scope);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=buttons->addButton("Copy interchange receipt",QDialogButtonBox::ActionRole);lay->addWidget(buttons);
    QObject::connect(copy,&QPushButton::clicked,&d,[&]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(r).toJson(QJsonDocument::Indented)));});QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);auto*s=QGuiApplication::primaryScreen();auto z=s?s->availableGeometry().size():QSize(900,650);d.resize(qMin(750,z.width()-32),qMin(500,z.height()-55));d.exec();
}
void MainWindow::chooseInterchange(){
    if(!model_||model_->stale||(!model_->verifiedArchive&&!model_->expertInterchange))return;
    const bool unpack=model_->verifiedArchive;const QString ext=unpack?".safetensors":".moex";
    QString save=QFileDialog::getSaveFileName(this,unpack?"Save standalone expert tensors as new file":"Restore original MOEX into new file",QFileInfo(model_->path).absoluteDir().filePath(QFileInfo(model_->path).completeBaseName()+(unpack?"-expert-tensors":"-restored")+ext),unpack?"Standalone expert tensors (*.safetensors)":"Restored expert archive (*.moex)");
    if(save.isEmpty())return;
    const QString in=model_->path,expected=model_->headerHash;auto result=std::make_shared<QJsonObject>();runJob("Verifying portable expert copy…",[=](const Progress&p){*result=bridgeExpert(in,save,expected,p);},[=](const QString&e){if(!e.isEmpty()){fail(e,false);return;}footer_->setText("Verified expert interchange · original unchanged");showInterchangeReceipt(*result,this);});
}
