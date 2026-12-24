namespace{
class KimiLatentPlot final:public QWidget{
    QJsonArray data_;double peak_=0.;int selected_=0;std::function<void(int)> pick_;
    QRectF area()const{return QRectF(8,19,qMax(1,width()-16),qMax(1,height()-39));}
public:
    explicit KimiLatentPlot(std::function<void(int)>p):pick_(std::move(p)){setAccessibleName("SiTU stage coordinate field");setFocusPolicy(Qt::StrongFocus);setMinimumHeight(103);}
    void showStage(QJsonArray a,double peak,int j){data_=std::move(a);peak_=peak;selected_=j;setAccessibleDescription(QString("%1 exact stage values. Pixel buckets show min/max envelopes, not one bar per coordinate. Common symmetric scale across inputs. Selected coordinate %2, value %3.").arg(data_.size()).arg(j).arg(data_[j].toDouble(),0,'g',12));update();}
protected:
    void paintEvent(QPaintEvent*)override{
        QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.fillRect(rect(),QColor("#0e1925"));const auto a=area();p.setFont(uiFont(8));p.setPen(Muted);
        p.drawText(QRectF(8,1,width()-16,16),Qt::AlignLeft,QString("SHARED STAGE SCALE  ±%1").arg(peak_,0,'g',5));
        if(data_.isEmpty())return;
        const double mid=a.center().y(),unit=(a.height()*.46)/(peak_>0?peak_:1.);const int buckets=qMax(1,qMin(data_.size(),int(a.width())));const double step=a.width()/buckets;
        p.setPen(QPen(Border,1));p.drawLine(QPointF(a.left(),mid),QPointF(a.right(),mid));
        for(int q=0;q<buckets;++q){int first=q*data_.size()/buckets,last=(q+1)*data_.size()/buckets;double lo=0.,hi=0.;for(int j=first;j<last;++j){double v=data_[j].toDouble();lo=qMin(lo,v);hi=qMax(hi,v);}double x=a.left()+(q+.5)*step;p.setPen(QPen(QColor("#57d6c4"),qMax(1.,step*.74)));if(hi>0)p.drawLine(QPointF(x,mid),QPointF(x,mid-hi*unit));p.setPen(QPen(QColor("#a498ef"),qMax(1.,step*.74)));if(lo<0)p.drawLine(QPointF(x,mid),QPointF(x,mid-lo*unit));}
        const double sx=a.left()+(selected_+.5)*a.width()/data_.size(),sy=mid-data_[selected_].toDouble()*unit;p.setPen(QPen(QColor("#f4c77d"),1));p.drawLine(QPointF(sx,a.top()),QPointF(sx,a.bottom()));p.setBrush(QColor("#f4c77d"));p.drawEllipse(QPointF(sx,sy),3,3);
        p.setPen(Muted);p.drawText(QRectF(8,height()-18,width()-16,17),Qt::AlignLeft,QString("0  ·  MIN/MAX ENVELOPE · PICK INDEX"));p.drawText(QRectF(8,height()-18,width()-16,17),Qt::AlignRight,QString::number(data_.size()-1));
    }
    void mousePressEvent(QMouseEvent*e)override{auto a=area();if(e->button()==Qt::LeftButton&&a.contains(e->pos())&&!data_.isEmpty()){setFocus();pick_(qBound(0,int((e->pos().x()-a.left())/a.width()*data_.size()),data_.size()-1));}}
    void keyPressEvent(QKeyEvent*e)override{int d=e->key()==Qt::Key_Left?-1:e->key()==Qt::Key_Right?1:0;if(d&&!data_.isEmpty()){pick_(qBound(0,selected_+d,data_.size()-1));e->accept();}else QWidget::keyPressEvent(e);}
};
bool chooseKimiLatentInput(QWidget*parent,QString&path){
    QDialog d(parent);d.setWindowTitle("Kimi · diagnostic inputs");auto*v=new QVBoxLayout(&d);auto*t=label("Supply latent coordinates only (3584). No token IDs or residual vectors.","small");t->setWordWrap(true);v->addWidget(t);auto*choice=new QComboBox;choice->setAccessibleName("Kimi latent input source");choice->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Fixed);choice->addItems({"Four fixed diagnostic vectors","Local vector JSON…"});v->addWidget(choice);auto*b=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);v->addWidget(b);QObject::connect(b,&QDialogButtonBox::accepted,&d,&QDialog::accept);QObject::connect(b,&QDialogButtonBox::rejected,&d,&QDialog::reject);d.resize(290,d.sizeHint().height());if(d.exec()!=QDialog::Accepted)return false;
    if(choice->currentIndex()==1){path=QFileDialog::getOpenFileName(parent,"Choose local 3584-wide vectors",{}, "Probe vectors (*.json)");return !path.isEmpty();}return true;
}
}
void showKimiLatentResults(const QJsonObject&receipt,QWidget*parent){
    QDialog d(parent);d.setWindowTitle("Kimi · latent SiTU");d.setAccessibleName("Kimi isolated latent SiTU responses");
    auto*root=new QVBoxLayout(&d);root->setContentsMargins(10,6,10,6);root->setSpacing(4);
    auto*badge=label(receipt["synthetic"].toBool()?"SYNTHETIC CONTROL":"KIMI   /   L1 · E0   /   VERIFIED RANGE","eyebrow");root->addWidget(badge);
    auto*limit=label("Latent-only FP64 math · no adapters, router or target edits","neutralBadge");limit->setWordWrap(true);limit->setAccessibleName("Kimi latent diagnostic limitations");root->addWidget(limit);
    auto*scroll=new QScrollArea;scroll->setFrameShape(QFrame::NoFrame);scroll->setWidgetResizable(true);scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);auto*body=new QWidget;auto*v=new QVBoxLayout(body);v->setContentsMargins(1,1,3,1);v->setSpacing(4);scroll->setWidget(body);root->addWidget(scroll,1);
    const auto probes=receipt["probes"].toArray();auto*inputs=new QComboBox;inputs->setAccessibleName("Kimi latent diagnostic vector");inputs->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Fixed);inputs->setMinimumWidth(0);inputs->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);inputs->setMinimumContentsLength(4);for(auto p:probes)inputs->addItem(p.toObject()["label"].toString());v->addWidget(inputs);
    auto*stage=new QComboBox;stage->setAccessibleName("Kimi latent calculation stage");stage->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Fixed);stage->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);stage->setMinimumContentsLength(5);const QStringList keys{"input","gate","up","gateActivated","upClipped","mixed","output"};stage->addItems({"1 · Supplied latent input","2A · W1 · gate preactivation","2B · W3 · up preactivation","3A · Gate · β = 4","3B · Up · β = 25","4 · Product of both limbs","5 · W2 · latent output"});stage->setCurrentIndex(6);v->addWidget(stage);
    auto*coord=new QSpinBox;coord->setPrefix("Coordinate ");coord->setAccessibleName("Exact latent stage coordinate");auto*plot=new KimiLatentPlot([=](int j){coord->setValue(j);});v->addWidget(plot,1);v->addWidget(coord);
    auto*detail=label("","small");detail->setWordWrap(true);detail->setAccessibleName("Exact SiTU stage value and statistics");v->addWidget(detail);
    auto*desc=label(receipt["synthetic"].toBool()?QString("Manufactured %1-axis arithmetic control; no external model or residual operator.").arg(receipt["latentWidth"].toInt()):QString("%1 input axes → two %2-channel projections → SiTU product → %1 output axes. Gate uses tanh with β4 and sigmoid; up uses tanh with β25. Binary64 math over decoded stored coefficients, not a reconstruction of the original quantized kernel or external %3-wide residual operator.").arg(receipt["latentWidth"].toInt()).arg(receipt["intermediateWidth"].toInt()).arg(receipt["externalResidualWidth"].toInt()),"small");desc->setWordWrap(true);v->addWidget(desc);
    QMap<QString,double> peaks;for(const auto&k:keys)for(auto p:probes)peaks[k]=qMax(peaks[k],p.toObject()[k].toObject()["maxAbs"].toDouble());
    const auto draw=[=]{const auto k=keys[stage->currentIndex()];const auto row=probes[inputs->currentIndex()].toObject(),data=row[k].toObject();const auto a=data["coordinates"].toArray();inputs->setToolTip(inputs->currentText());inputs->setAccessibleDescription(inputs->currentText());{QSignalBlocker guard(coord);coord->setRange(0,a.size()-1);}int j=coord->value();plot->showStage(a,peaks[k],j);detail->setText(QString("%1[%2] = %3  ·  RMS %4  ·  peak %5").arg(k).arg(j).arg(a[j].toDouble(),0,'g',12).arg(data["rms"].toDouble(),0,'g',7).arg(data["maxAbs"].toDouble(),0,'g',7));};
    QObject::connect(stage,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[=](int){draw();});QObject::connect(inputs,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[=](int){draw();});QObject::connect(coord,QOverload<int>::of(&QSpinBox::valueChanged),&d,[=](int){draw();});draw();
    auto*bb=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=bb->addButton("Copy JSON",QDialogButtonBox::ActionRole);copy->setAccessibleName("Copy complete Kimi latent diagnostic receipt");root->addWidget(bb);QObject::connect(copy,&QPushButton::clicked,&d,[receipt]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(receipt).toJson(QJsonDocument::Compact)));});QObject::connect(bb,&QDialogButtonBox::rejected,&d,&QDialog::reject);
    auto*screen=QApplication::primaryScreen();auto avail=screen?screen->availableGeometry().size():QSize(800,600);if(avail.height()<340)plot->setMinimumHeight(94);d.resize(qMin(650,avail.width()-20),qMin(485,avail.height()-44));d.exec();
}
namespace{
void runKimiLatentModal(QWidget*parent,std::function<QJsonObject(const Progress&)> work){
    QProgressDialog progress("Verifying the original range and calculating SiTU…","Cancel",0,1000,parent);progress.setWindowTitle("Kimi · local latent calculation");progress.setAccessibleName("Kimi latent operation progress");progress.setWindowModality(Qt::WindowModal);progress.setMinimumDuration(0);progress.setAutoClose(false);progress.setAutoReset(false);progress.show();
    std::atomic_bool canceled{false};QJsonObject result;QString failure;QEventLoop loop;
    QObject::connect(&progress,&QProgressDialog::canceled,&progress,[&]{canceled.store(true);});
    std::unique_ptr<QThread> worker(QThread::create([&]{try{result=work([&](const QString&phase,U64 done,U64 total){if(canceled.load())return false;QMetaObject::invokeMethod(&progress,[&,phase,done,total]{if(!canceled.load()){progress.setLabelText(phase);progress.setValue(total?int(1000.*double(done)/double(total)):0);}},Qt::QueuedConnection);return true;});}catch(const std::exception&e){failure=QString::fromUtf8(e.what());}}));
    QObject::connect(worker.get(),&QThread::finished,&loop,&QEventLoop::quit);worker->start();loop.exec();worker->wait();{QSignalBlocker guard(&progress);progress.close();}
    if(canceled.load())return;
    if(!failure.isEmpty()){QMessageBox::warning(parent,"Kimi computation refused",failure);return;}
    showKimiLatentResults(result,parent);
}
}
void MainWindow::chooseKimiLatent(){
    auto index=QFileDialog::getOpenFileName(this,"Choose the pinned Kimi index",{},"Local index (*.json)");if(index.isEmpty())return;
    auto config=QFileDialog::getOpenFileName(this,"Choose the pinned Kimi configuration",{},"Local config (*.json)");if(config.isEmpty())return;
    auto header=QFileDialog::getOpenFileName(this,"Choose the pinned shard-02 header",{},"Local metadata (*.json *.bin);;All files (*)");if(header.isEmpty())return;
    auto slice=QFileDialog::getOpenFileName(this,"Choose the pinned L1/E0 range",{},"Local six-plane range (*.bin)");if(slice.isEmpty())return;QString inputs;if(!chooseKimiLatentInput(this,inputs))return;
    runKimiLatentModal(this,[=](const Progress&pg){const auto cat=readCatalog(index,pg);const auto meta=readKimiMetadata(cat,config,header);return probeKimiLatent(readKimiRegion(cat,meta,slice,pg),inputs,pg);});
}
