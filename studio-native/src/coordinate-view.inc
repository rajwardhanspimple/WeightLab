// Two actual stored-coordinate assignments, displayed as an index diagram, not learned edges.
class ProjectionRibbon final:public QWidget{
    int h_=1,j_=0,parity_=0;QJsonArray a_,b_,c_;double peak_=0;std::function<void(int)> pick_;
    QRectF plot()const{return {55.,72.,double(qMax(8,width()-69)),double(qMax(12,height()-88))};}
public:
    explicit ProjectionRibbon(std::function<void(int)>p):pick_(std::move(p)){setMinimumHeight(130);setAccessibleName("Declared coordinate map and shared-scale outputs");}
    void bind(int j,int p,QJsonArray a,QJsonArray b,QJsonArray c){h_=a.size();j_=j;parity_=p;a_=a;b_=b;c_=c;peak_=0;for(const auto&v:{a,b,c})for(const auto&e:v)peak_=qMax(peak_,std::abs(e.toDouble()));
        setAccessibleDescription(QString("Receiver coordinate %1 uses source input and output coordinate %2. All traces share amplitude ±%3.").arg(j).arg(2*j+p).arg(peak_,0,'g',6));update();}
protected:
    void paintEvent(QPaintEvent*)override{QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.fillRect(rect(),QColor("#101b2b"));if(a_.isEmpty())return;
        const auto r=plot();double x=r.left(),w=r.width();int n=qMin(h_,16);p.setFont(uiFont(8));p.setPen(Ink);p.drawText(QRectF(x,0,w,17),Qt::AlignLeft,QString("INDEX MAP  /  j → 2j + %1   ·   selected %2 → %3").arg(parity_).arg(j_).arg(2*j_+parity_));
        auto pos=[&](double frac,int tier){return QPointF(x+w*.94*frac+(tier==0?0:8),tier==0?43.:23.);};
        for(int i=0;i<n;i++){double l=double(i)/n,h=double(i+1)/n;bool chosen=i==qMin(n-1,int(qint64(j_)*n/h_));QPolygonF poly;poly<<pos(l,0)<<pos(h,0)<<pos(h,1)<<pos(l,1);
            p.setPen(QPen(chosen?QColor("#fbdea2"):QColor("#3e6e74"),chosen?2:1));p.setBrush(chosen?QColor("#5c6b5c"):QColor(i%2?"#183940":"#20484c"));p.drawPolygon(poly);}
        p.setPen(Muted);p.drawText(QRectF(x,49,w,17),Qt::AlignLeft,"RESPONSE   ·   shared axis ±"+QString::number(peak_,'g',4));
        p.setPen(QPen(QColor("#405164"),1));p.drawLine(r.topLeft(),r.bottomLeft());p.drawLine(QPointF(r.left(),r.center().y()),QPointF(r.right(),r.center().y()));
        p.setPen(Muted);p.drawText(QRectF(1,r.top()-2,50,16),Qt::AlignRight,"+peak");p.drawText(QRectF(1,r.center().y()-8,50,16),Qt::AlignRight,"0");p.drawText(QRectF(1,r.bottom()-11,50,16),Qt::AlignRight,"−peak");
        p.save();p.setClipRect(r.adjusted(-1,-1,1,1));int bins=qMin(h_,qMax(1,int(r.width())));
        auto curve=[&](const QJsonArray&v,QColor color){p.setPen(QPen(color,1.2));QPointF last;for(int i=0;i<bins;i++){int lo=i*h_/bins,hi=(i+1)*h_/bins;double base=v[lo].toDouble(),mn=base,mx=base;for(int k=lo+1;k<hi;k++){double z=v[k].toDouble();mn=qMin(mn,z);mx=qMax(mx,z);}double px=r.left()+(i+.5)*w/bins;auto y=[&](double z){return r.center().y()-(peak_>0?z/peak_:0)*r.height()*.48;};QPointF pt(px,y(base));if(i)p.drawLine(last,pt);p.drawLine(QPointF(px,y(mn)),QPointF(px,y(mx)));last=pt;}};
        curve(c_,QColor("#8198be"));curve(a_,QColor("#a899ee"));curve(b_,QColor("#63dfc4"));double sel=r.left()+(j_+.5)*w/h_;p.setPen(QPen(QColor("#f1dca4"),1,Qt::DashLine));p.drawLine(QPointF(sel,r.top()),QPointF(sel,r.bottom()));p.restore();}
    void mousePressEvent(QMouseEvent*e)override{auto r=plot();if(e->button()==Qt::LeftButton&&r.contains(e->pos())&&h_>0)pick_(qBound(0,int((e->pos().x()-r.left())/r.width()*h_),h_-1));else QWidget::mousePressEvent(e);}
};
int showCoordinateProjection(const QJsonObject&s,QWidget*parent,bool allowWrite){
    int requested=-1;
    QDialog d(parent);d.setWindowTitle("WeightLab · Projection bench");d.setAccessibleName("Coordinate projection bench");
    auto*main=new QVBoxLayout(&d);main->setContentsMargins(10,7,10,7);main->setSpacing(3);auto*top=label("PROJECTION BENCH   /   FIXED COORDINATES","eyebrow");main->addWidget(top);
    auto*sc=new QScrollArea;sc->setWidgetResizable(true);sc->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);sc->setFrameShape(QFrame::NoFrame);auto*body=new QWidget;auto*v=new QVBoxLayout(body);v->setContentsMargins(3,2,5,3);v->setSpacing(5);sc->setWidget(body);main->addWidget(sc,1);
    auto src=s["source"].toObject(),rec=s["receiver"].toObject();const int h=rec["hidden"].toInt(),f=rec["intermediate"].toInt();const auto rows=s["vectors"].toArray();
    auto*title=label(QString("Map %1 source axes to %2 receiver axes").arg(src["hidden"].toInt()).arg(h),"hero");title->setWordWrap(true);v->addWidget(title);
    auto*scope=label("Declared indices, not a learned alignment. Nothing is staged. Receiver values are a comparison, not ground truth.","small");scope->setWordWrap(true);v->addWidget(scope);
    auto*row=new QHBoxLayout;auto*vec=new QComboBox;vec->setAccessibleName("Projection input vector");for(auto a:rows)vec->addItem(a.toObject()["label"].toString());vec->setCurrentIndex(rows.size()>1?1:0);vec->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Fixed);
    auto*side=new QComboBox;side->setAccessibleName("Source hidden coordinate bank");side->addItems({"Even: 2j","Odd: 2j + 1"});row->addWidget(vec,1);row->addWidget(side);v->addLayout(row);
    auto*axis=new QSpinBox;axis->setAccessibleName("Projected receiver coordinate");axis->setRange(0,h-1);axis->setPrefix("j = ");auto*chart=new ProjectionRibbon([=](int i){axis->setValue(i);});v->addWidget(chart,1);
    auto*legend=label(QString("Silver  receiver   ·   Violet  full FFN %1   ·   Mint  first %2").arg(src["intermediate"].toInt()).arg(f),"small");legend->setWordWrap(true);v->addWidget(legend);
    auto*inspect=new QHBoxLayout;inspect->addWidget(axis);auto*values=label("","small");values->setAccessibleName("Measured receiver and mapped outputs");values->setWordWrap(true);inspect->addWidget(values,1);v->addLayout(inspect);
    auto*metric=label("","small");metric->setAccessibleName("Crop versus full error");metric->setWordWrap(true);v->addWidget(metric);
    auto draw=[&]{auto recRow=rows[vec->currentIndex()].toObject();auto vals=recRow["coordinates"].toObject();bool odd=side->currentIndex()==1;QString name=odd?"odd":"even";int j=axis->value();
        auto full=vals[name+"Full"].toArray(),crop=vals[name+"Crop"].toArray(),target=vals["receiver"].toArray();chart->bind(j,odd,full,crop,target);
        values->setText(QString("Source %1  ·  receiver %2  /  full %3  /  cropped %4").arg(2*j+int(odd)).arg(target[j].toDouble(),0,'g',8).arg(full[j].toDouble(),0,'g',8).arg(crop[j].toDouble(),0,'g',8));auto delta=recRow["deltas"].toObject()[name+"CropVsFull"].toObject();
        metric->setText(QString("First %1 vs all %2 source channels: RMS %3 · relative L2 %4").arg(f).arg(src["intermediate"].toInt()).arg(delta["rms"].toDouble(),0,'g',6).arg(delta["relativeL2"].isNull()?"unavailable (zero reference)":QString::number(delta["relativeL2"].toDouble(),'g',6)));};
    QObject::connect(axis,QOverload<int>::of(&QSpinBox::valueChanged),&d,[&](int){draw();});for(auto*b:{vec,side})QObject::connect(b,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){draw();});
    if(allowWrite){auto*write=new QPushButton("Save cropped expert…");write->setAccessibleName("Save selected parity as a new derived MOEX");write->setToolTip("Save the mint, receiver-width operator only; no checkpoint edit.");v->addWidget(write);QObject::connect(write,&QPushButton::clicked,&d,[&]{requested=side->currentIndex();d.accept();});}
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=buttons->addButton("Copy receipt JSON",QDialogButtonBox::ActionRole);QObject::connect(copy,&QPushButton::clicked,&d,[s]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(s).toJson(QJsonDocument::Compact)));});QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);main->addWidget(buttons);draw();
    auto screen=QApplication::primaryScreen();auto size=screen?screen->availableGeometry().size():QSize(900,650);d.resize(qMin(760,size.width()-20),qMin(495,size.height()-44));d.exec();return requested;
}
void MainWindow::chooseCoordinateProjection(){
    if(!model_||!model_->canProbe())return;
    const QString src=model_->path,manifest=model_->manifestHash;
    QString receiver=QFileDialog::getOpenFileName(this,"Choose half-width receiver expert",{},"Verified expert (*.moex)");if(receiver.isEmpty())return;
    QDialog d(this);d.setAccessibleName("Set up coordinate projection");d.setWindowTitle("Set up projection bench");auto*l=new QVBoxLayout(&d);auto*desc=label("Compare two fixed index maps. Neither establishes a shared basis. Use receiver-width vectors.","small");desc->setWordWrap(true);l->addWidget(desc);
    auto*k=new QComboBox;k->addItems({"Four fixed diagnostic vectors","Choose local vectors…"});k->setAccessibleName("Projection vector source");l->addWidget(k);auto*btn=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);btn->button(QDialogButtonBox::Ok)->setText("Compare maps");l->addWidget(btn);QObject::connect(btn,&QDialogButtonBox::accepted,&d,&QDialog::accept);QObject::connect(btn,&QDialogButtonBox::rejected,&d,&QDialog::reject);if(d.exec()!=QDialog::Accepted)return;QString inputs;
    if(k->currentIndex()==1){inputs=QFileDialog::getOpenFileName(this,"Choose receiver-width diagnostic vectors",{},"Vectors (*.json)");if(inputs.isEmpty())return;}auto out=std::make_shared<QJsonObject>();
    runJob("Comparing declared source coordinates…",[=](const Progress&pg){*out=compareCoordinateProjection(src,receiver,inputs,manifest,pg);},[=](const QString&e){if(!e.isEmpty()){fail(e,false);return;}if(int p=showCoordinateProjection(*out,this,true);p>=0){const auto dst=QFileDialog::getSaveFileName(this,"Save cropped coordinate expert as a NEW file",{},"Derived expert (*.moex)");if(dst.isEmpty())return;auto receipt=std::make_shared<QJsonObject>();const auto ssha=(*out)["source"].toObject()["archiveSHA256"].toString(),rsha=(*out)["receiver"].toObject()["archiveSHA256"].toString();runJob("Writing new derived operator…",[=](const Progress&pg){*receipt=exportProjectedExpert(src,receiver,p,dst,ssha,rsha,pg);},[=](const QString&e){if(!e.isEmpty()){fail(e,true);return;}showDerivedReceipt(*receipt,"New derived expert saved");});}});
}
