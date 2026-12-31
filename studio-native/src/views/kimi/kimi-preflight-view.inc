// Storage strip: compared widths encode only fields declared by config. Not dataflow.
class KimiWidths final:public QWidget{
    QJsonObject profile_,ref_;
public:KimiWidths(){setMinimumHeight(100);setMinimumWidth(225);setAccessibleName("Profile widths compared on one linear scale");}
    void set(const QJsonObject&p,const QJsonObject&r){profile_=p;ref_=r;setAccessibleDescription(QString("Kimi: residual %1, routed latent %2, intermediate %3; widths are not aligned coordinates.").arg(p["residualWidth"].toInt()).arg(p["routedLatentWidth"].toInt()).arg(p["intermediateWidth"].toInt()));update();}
protected:void paintEvent(QPaintEvent*)override{
    QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.fillRect(rect(),QColor("#0d1724"));
    QVector<QPair<QString,int>> rows{{"Residual",profile_["residualWidth"].toInt()},{"Routed latent",profile_["routedLatentWidth"].toInt()},{"Routed FFN",profile_["intermediateWidth"].toInt()}};
    if(ref_["referenceLoaded"].toBool()){rows<<qMakePair(QString("Ref. hidden"),ref_["referenceHidden"].toInt())<<qMakePair(QString("Ref. FFN"),ref_["referenceIntermediate"].toInt());}
    int scale=1;for(const auto&r:rows)scale=qMax(scale,r.second);
    const int left=106,right=53,span=qMax(1,width()-left-right),step=qMin(23,(height()-12)/rows.size());
    for(int i=0;i<rows.size();i++){int y=6+i*step;double w=span*double(rows[i].second)/scale;p.setPen(QColor("#b6cbd8"));p.drawText(QRect(7,y,94,step),Qt::AlignVCenter,rows[i].first);
        p.setPen(Qt::NoPen);p.setBrush(QColor("#233348"));p.drawRoundedRect(QRectF(left,y+step*.31,span,step*.38),3,3);
        p.setBrush(i>=3?QColor("#d6a364"):i==0?QColor("#6b8db7"):QColor("#55cbc3"));p.drawRoundedRect(QRectF(left,y+step*.31,w,step*.38),3,3);
        p.setPen(QColor("#deebf0"));p.drawText(QRect(width()-right,y,right-6,step),Qt::AlignRight|Qt::AlignVCenter,QString::number(rows[i].second));}
}};
void showKimiPreflight(const CatalogData&c,const KimiMetadata&m,int initLayer,int initExpert,QWidget*parent){
    QDialog d(parent);d.setWindowTitle("WeightLab · Kimi contract preflight");d.setAccessibleName("Kimi expert compatibility preflight");
    auto*v=new QVBoxLayout(&d);v->setContentsMargins(10,7,10,7);v->setSpacing(4);
    auto*title=label("KIMI K3.1-PRO  /  CONTRACT PREFLIGHT","eyebrow");v->addWidget(title);
    auto*verdict=label("No direct transplant  ·  metadata evidence only","hero");verdict->setWordWrap(true);verdict->setAccessibleName("Kimi preflight transfer verdict");v->addWidget(verdict);
    auto*line=new QHBoxLayout;auto*l=new QSpinBox,*e=new QSpinBox;l->setRange(1,92);l->setValue(initLayer);e->setRange(0,895);e->setValue(initExpert);l->setPrefix("L ");e->setPrefix("E ");l->setAccessibleName("Kimi routed layer");e->setAccessibleName("Kimi expert slot");line->addWidget(label("Routed layer / slot","small"));line->addWidget(l);line->addWidget(e);line->addStretch();v->addLayout(line);
    auto*body=new QScrollArea;body->setWidgetResizable(true);body->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);body->setMinimumHeight(70);auto*surface=new QWidget;auto*stack=new QVBoxLayout(surface);stack->setSpacing(5);stack->setContentsMargins(3,2,3,4);
    auto*summary=label("","small");summary->setAccessibleName("Kimi preflight metadata coverage");summary->setWordWrap(true);stack->addWidget(summary);auto*inspectBytes=button("Open L1/E0 MXFP4 bytes…");inspectBytes->setAccessibleName("Open verified Kimi six-plane range");inspectBytes->setToolTip("Only L1/E0 is materialized by this source-range profile.");stack->addWidget(inspectBytes);
    auto*widths=new KimiWidths;stack->addWidget(widths);
    auto*geometry=label("Shared scale · widths, not aligned coordinates or signal flow.","small");geometry->setWordWrap(true);stack->addWidget(geometry);
    auto*why=label("","small");why->setAccessibleName("Kimi contract differences");why->setTextFormat(Qt::PlainText);why->setWordWrap(true);stack->addWidget(why);
    auto*table=new QTableWidget;table->setAccessibleName("Kimi expert and layer descriptor evidence");table->setColumnCount(3);table->setHorizontalHeaderLabels({"Role","Stored shape","Dtype / shard"});table->horizontalHeader()->setSectionResizeMode(0,QHeaderView::Stretch);table->horizontalHeader()->setSectionResizeMode(1,QHeaderView::ResizeToContents);table->horizontalHeader()->setSectionResizeMode(2,QHeaderView::ResizeToContents);table->verticalHeader()->hide();table->setSelectionBehavior(QAbstractItemView::SelectRows);table->setEditTriggers(QAbstractItemView::NoEditTriggers);table->setMinimumHeight(145);stack->addWidget(table);
    auto*detail=label("","small");detail->setAccessibleName("Selected Kimi storage interval");detail->setWordWrap(true);detail->setTextFormat(Qt::PlainText);stack->addWidget(detail);body->setWidget(surface);v->addWidget(body,1);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*load=buttons->addButton("Compare .moex…",QDialogButtonBox::ActionRole);auto*copy=buttons->addButton("Copy evidence",QDialogButtonBox::ActionRole);v->addWidget(buttons);
    Model ref;QJsonObject result;auto describe=[&]{const int i=table->currentRow();auto roles=result["roles"].toArray();if(i<0||i>=roles.size())return;auto r=roles[i].toObject();const bool known=r["absoluteStart"].isString();detail->setText(r["tensor"].toString()+"\n"+r["indexedShard"].toString()+(known?QString("  ·  file bytes [%1, %2), end exclusive. Header evidence only.").arg(r["absoluteStart"].toString(),r["absoluteEndExclusive"].toString()):QString("  ·  index name only; dtype, shape and offsets are unavailable for this role.")));};
    auto update=[&]{int row=qMax(0,table->currentRow());result=kimiExpertPreflight(c,m,l->value(),e->value(),ref.verifiedArchive?&ref:nullptr);auto profile=result["sourceProfile"].toObject(),comp=result["comparison"].toObject();auto records=result["roles"].toArray();
        summary->setText(QString("%1 / 11 recorded shapes · %2 index-only roles. No Kimi tensor payload read.").arg(result["descriptorCount"].toInt()).arg(result["indexOnlyCount"].toInt()));
        widths->set(profile,comp);widths->setMinimumHeight(comp["referenceLoaded"].toBool()?120:82);
        QString text=QString("Kimi: %1 · %2, group %3 · %4 of %5 routed slots, %6 router. Layer-wide latent projections and norm are separate from each expert.").arg(profile["declaredActivation"].toString(),profile["packedFormat"].toString()).arg(profile["scaleGroup"].toInt()).arg(profile["topK"].toInt()).arg(profile["routedExperts"].toInt()).arg(profile["routerActivation"].toString());
        if(comp["referenceLoaded"].toBool())text+=QString("\nReference: %1 · %2 %3 · L%4/E%5. Hidden %6; intermediate %7. Learned bases, operator equivalence and router acceptance are not established.").arg(comp["referenceCheckpoint"].toString(),comp["referenceProfile"].toString(),comp["referencePrecision"].toString()).arg(comp["referenceLayer"].toInt()).arg(comp["referenceSlot"].toInt()).arg(comp["referenceHidden"].toInt()).arg(comp["referenceIntermediate"].toInt());
        else {text+="\nNo reference archive selected. Comparing geometry cannot establish learned coordinates or model quality.";}
        why->setText(text);
        {QSignalBlocker block(table);table->setRowCount(records.size());for(int i=0;i<records.size();i++){auto r=records[i].toObject();QStringList dims;for(auto x:r["storedShape"].toArray())dims<<QString::number(x.toInt());QString suffix=r["indexedShard"].toString().mid(6,5);for(int col=0;col<3;col++){QString val=col==0?r["role"].toString():col==1?(dims.isEmpty()?"Unknown":dims.join(" × ")):(r["dtype"].isString()?r["dtype"].toString():"Unknown")+QString(" / %1").arg(suffix);auto*i0=new QTableWidgetItem(val);i0->setToolTip(r["tensor"].toString()+"\n"+r["evidence"].toString());table->setItem(i,col,i0);}}table->setCurrentCell(qBound(0,row,records.size()-1),0);}describe();
    };
    QObject::connect(table,&QTableWidget::currentCellChanged,&d,[&](int,int,int,int){describe();});QObject::connect(l,QOverload<int>::of(&QSpinBox::valueChanged),&d,[&](int){update();});QObject::connect(e,QOverload<int>::of(&QSpinBox::valueChanged),&d,[&](int){update();});
    auto refreshBytes=[&]{inspectBytes->setEnabled(l->value()==1&&e->value()==0);};for(auto*s:{l,e})QObject::connect(s,QOverload<int>::of(&QSpinBox::valueChanged),&d,[&](int){refreshBytes();});refreshBytes();
    QObject::connect(inspectBytes,&QPushButton::clicked,&d,[&]{auto p=QFileDialog::getOpenFileName(&d,"Choose the pinned 17,547,264-byte Kimi L1/E0 capture",{},"Raw local capture (*.bin);;All files (*)");if(p.isEmpty())return;try{auto region=readKimiRegion(c,m,p);showKimiBlockLab(region,&d);}catch(const std::exception&x){QMessageBox::warning(&d,"Kimi range not verified",QString::fromUtf8(x.what()));}});
    QObject::connect(copy,&QPushButton::clicked,&d,[&]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(result).toJson()));});
    QObject::connect(load,&QPushButton::clicked,&d,[&]{auto path=QFileDialog::getOpenFileName(&d,"Choose a reference expert; no checkpoint will be modified",{},"Verified expert (*.moex)");if(path.isEmpty())return;
        QProgressDialog progress("Verifying the local reference archive…","Cancel",0,0,&d);progress.setWindowModality(Qt::WindowModal);progress.setMinimumDuration(0);progress.setAutoClose(false);progress.show();
        QEventLoop loop;std::atomic_bool canceled{false};Model candidate;QString failure;
        QObject::connect(&progress,&QProgressDialog::canceled,&d,[&]{canceled.store(true);});
        std::unique_ptr<QThread> worker(QThread::create([&]{try{candidate=readKimiReference(path,[&](const QString&,U64,U64){return !canceled.load();});}catch(const std::exception&e){failure=QString::fromUtf8(e.what());}}));
        QObject::connect(worker.get(),&QThread::finished,&loop,&QEventLoop::quit);worker->start();loop.exec();worker->wait();
        {QSignalBlocker quiet(&progress);progress.close();}
        if(canceled.load())return;
        if(!failure.isEmpty()){QMessageBox::warning(&d,"Reference was not accepted",failure);return;}ref=std::move(candidate);update();
    });
    QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);update();
    auto*screen=QGuiApplication::primaryScreen();QSize extent=screen?screen->availableGeometry().size():QSize(1024,720);if(parent&&parent->width()>260&&parent->height()>200)extent=extent.boundedTo(parent->size());
    d.resize(qMax(300,qMin(820,extent.width()-20)),qMax(230,qMin(565,extent.height()-42)));d.exec();
}
