namespace {
class ResponseEnvelope final: public QWidget{
public:ResponseEnvelope(){setMinimumHeight(80);setAccessibleName("Output coordinate envelope");}
    void display(const QJsonArray&a,double scale,bool shared){v=a;peak=scale;mode=shared?"shared across inputs":"auto-scaled per selected input";setAccessibleDescription(QString("%1 coordinates; %2; displayed axis ±%3, zero at center.").arg(a.size()).arg(mode).arg(peak,0,'g',6));update();}
protected:void paintEvent(QPaintEvent*)override{
    QPainter p(this);p.fillRect(rect(),QColor("#0d1924"));auto box=QRectF(rect()).adjusted(82,12,-10,-20);if(v.isEmpty()||box.width()<2)return;double denom=peak>0?peak:1;
    p.setPen(Muted);p.setFont(uiFont(8));p.drawText(QRectF(2,box.top()-7,73,15),Qt::AlignRight,peak>0?"+"+QString::number(peak,'g',4):"0");p.drawText(QRectF(2,box.center().y()-7,73,15),Qt::AlignRight,"0");p.drawText(QRectF(2,box.bottom()-7,73,15),Qt::AlignRight,peak>0?"−"+QString::number(peak,'g',4):"0");
    double mid=box.center().y();p.setPen(QPen(Border,1));p.drawLine(QPointF(box.left(),mid),QPointF(box.right(),mid));p.setPen(QPen(Accent,2));int n=v.size(),bins=qMin(n,qMin(160,qMax(1,int(box.width()/3))));
    for(int k=0;k<bins;++k){double lo=v[k*n/bins].toDouble(),hi=lo;for(int j=k*n/bins;j<(k+1)*n/bins;++j){lo=qMin(lo,v[j].toDouble());hi=qMax(hi,v[j].toDouble());}double x=box.left()+(k+.5)*box.width()/bins;
      auto y=[&](double a){return mid-a/denom*box.height()*.5;};p.drawLine(QPointF(x,y(hi)),QPointF(x,y(lo)));if(lo==hi)p.drawPoint(QPointF(x,y(lo)));}
    p.setPen(Muted);p.setFont(uiFont(8));p.drawText(QRectF(8,height()-17,width()-16,15),Qt::AlignRight,QString("coordinates 0 … %1 · contiguous min/max bins").arg(n-1));}
private:QJsonArray v;double peak=0;QString mode;
};
}
void showProbeResults(const QJsonObject&r,QWidget*parent){
    QDialog d(parent);d.setWindowTitle("WeightLab · Expert Probe Lab");auto*lay=new QVBoxLayout(&d);lay->setContentsMargins(16,12,16,12);lay->addWidget(label("EXPERT PROBE LAB   /   LOCAL NUMERICAL RESPONSE","eyebrow"));lay->addWidget(label(QString("Layer %1   /   expert %2").arg(r["layer"].toInt()).arg(r["slot"].toInt()),"hero"));
    auto*desc=label(r["inputKind"].toString()+" · "+r["precision"].toString()+" weights · binary64 accumulation; not a quality score.","small");desc->setWordWrap(true);lay->addWidget(desc);
    lay->addWidget(label(QString("Input %1   →   SiLU(Gate) × Up %2   →   Down %1").arg(r["hidden"].toInt()).arg(r["intermediate"].toInt()),"badge"));
    auto*select=new QComboBox;select->setAccessibleName("Diagnostic input vector");auto probes=r["probes"].toArray();for(auto v:probes)select->addItem(v.toObject()["label"].toString());lay->addWidget(select);
    auto*scale=new QComboBox;scale->setAccessibleName("Output chart scale");scale->addItem("Shared scale across all inputs");scale->addItem("Auto-scale selected input");lay->addWidget(scale);double globalPeak=0;for(const auto&p:probes)globalPeak=qMax(globalPeak,p.toObject()["output"].toObject()["maxAbs"].toDouble());
    auto*statsLine=label("","small");statsLine->setWordWrap(true);lay->addWidget(statsLine);auto*chart=new ResponseEnvelope;lay->addWidget(chart,1);
    auto*coord=new QSpinBox;coord->setAccessibleName("Output coordinate index");coord->setRange(0,r["hidden"].toInt()-1);auto*row=new QHBoxLayout;row->addWidget(label("Inspect coordinate"));row->addWidget(coord);auto*val=label("","badge");val->setAccessibleName("Exact output coordinate value");row->addWidget(val,1);lay->addLayout(row);
    auto*scope=label(r["scope"].toString(),"small");scope->setWordWrap(true);lay->addWidget(scope);auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=buttons->addButton("Copy response JSON",QDialogButtonBox::ActionRole);lay->addWidget(buttons);
    auto update=[&]{auto o=probes[select->currentIndex()].toObject();auto a=o["outputCoordinates"].toArray();const bool shared=scale->currentIndex()==0;const double peak=shared?globalPeak:o["output"].toObject()["maxAbs"].toDouble();chart->display(a,peak,shared);val->setText(QString::number(a[coord->value()].toDouble(),'g',17));auto rms=[&](QString k){return QString::number(o[k].toObject()["rms"].toDouble(),'g',6);};statsLine->setText(QString("RMS  ·  gate %1  ·  up %2  ·  SiLU(gate) × up %3  ·  output %4").arg(rms("gate"),rms("up"),rms("siluTimesUp"),rms("output")));};
    QObject::connect(scale,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){update();});QObject::connect(select,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){update();});QObject::connect(coord,QOverload<int>::of(&QSpinBox::valueChanged),&d,[&](int){update();});QObject::connect(copy,&QPushButton::clicked,&d,[&]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(r).toJson(QJsonDocument::Indented)));});QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);
    select->setCurrentIndex(probes.size()>1?1:0);update();auto*s=QGuiApplication::primaryScreen();auto g=s?s->availableGeometry().size():QSize(800,600);d.resize(qMin(690,g.width()-30),qMin(500,g.height()-55));d.exec();
}
void MainWindow::chooseProbe(){if(!model_||model_->stale||!model_->verifiedArchive)return;QMessageBox choose(QMessageBox::Information,"Probe one archived expert","Choose inputs for the isolated SwiGLU expert.",QMessageBox::NoButton,this);choose.setInformativeText("Four fixed diagnostic vectors, or up to eight local vectors with the declared hidden width. No routing or whole-model evaluation.");
    auto*fixed=choose.addButton("Use fixed vectors",QMessageBox::AcceptRole);auto*local=choose.addButton("Load local vectors…",QMessageBox::ActionRole);choose.addButton(QMessageBox::Cancel);choose.exec();QString input;
    if(choose.clickedButton()==local){input=QFileDialog::getOpenFileName(this,"Open bounded probe vectors",{},"Local probe vectors (*.json)");if(input.isEmpty())return;}else if(choose.clickedButton()!=fixed)return;
    auto archive=model_->path,expected=model_->manifestHash;auto out=std::make_shared<QJsonObject>();runJob("Measuring isolated expert…",[=](const Progress&p){*out=probeExpert(archive,input,expected,p);},[=](const QString&e){if(!e.isEmpty()){fail(e,false);return;}footer_->setText("Measured one archived expert · no training");showProbeResults(*out,this);});
}
