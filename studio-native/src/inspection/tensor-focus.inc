// Native inspection plate: a glyph of the stored dimensions, not a network graph.
namespace {
QJsonObject focusRecord(const Model&m,const Tensor&t){
    QJsonArray shape;for(U64 n:t.shape)shape.append(QString::number(n));
    const QString source=t.shard>=0&&t.shard<m.shards.size()?m.shards[t.shard].name:m.filename;
    return {{"schema","weightlab.tensor-focus/1"},{"tensor",t.name},{"sourceFile",source},{"format",m.format},{"scope",t.scope},{"group",m.groupLabel(t.group)},{"layer",t.layer>=0?QJsonValue(t.layer):QJsonValue(QJsonValue::Null)},{"expertSlot",t.expert>=0?QJsonValue(t.expert):QJsonValue(QJsonValue::Null)},{"role",t.role},{"roleEvidence",t.roleEvidence},{"dtype",t.dtype},{"shape",shape},{"offsetBytes",QString::number(t.offset)},{"endExclusiveBytes",QString::number(t.offset+t.bytes)},{"storedBytes",QString::number(t.bytes)},{"sourceEvidence",m.verifiedArchive?"Verified MOEX manifest and stored range at open":m.expertInterchange?"Standalone interchange label; restore verifies archive identity":"Stored descriptor and file-relative range; role labels are name-derived"},{"view","Last three stored axes at most; log-compressed drawing, not activations or physical scale"}};
}
class TensorPlate final:public QWidget{
    const Tensor*t_=nullptr;QColor tone_;qreal yaw_=-.64,pitch_=.40;QPoint last_;bool drag_=false;
public:
    TensorPlate(){setMinimumSize(230,130);setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);setFocusPolicy(Qt::StrongFocus);setAccessibleName("Tensor geometry plate");setToolTip("Drag to orbit; arrow keys rotate; R resets the specimen camera. The model camera is unchanged.");setCursor(Qt::OpenHandCursor);}
    void display(const Tensor&t){t_=&t;tone_=roleColor(t.role);setAccessibleDescription(QString("%1, %2, shape %3. %4. %5. Log-compressed, guide lines are not individual values.").arg(t.name,t.dtype,shapeString(t.shape),t.shape.size()>3?QString("Last 3 of %1 stored axes").arg(t.shape.size()):QString("All %1 stored axes").arg(t.shape.size()),t.elements?QString("Stored nonempty tensor"):QString("Empty tensor; no filled volume")));update();}
    void reset(){yaw_=-.64;pitch_=.40;update();}
protected:
    void keyPressEvent(QKeyEvent*e)override{switch(e->key()){case Qt::Key_Left:yaw_-=.13;break;case Qt::Key_Right:yaw_+=.13;break;case Qt::Key_Up:pitch_=qMin(1.22,pitch_+.12);break;case Qt::Key_Down:pitch_=qMax(-1.22,pitch_-.12);break;case Qt::Key_R:reset();return;default:QWidget::keyPressEvent(e);return;}update();e->accept();}
    void mousePressEvent(QMouseEvent*e)override{if(e->button()==Qt::LeftButton){drag_=true;last_=e->pos();setFocus();setCursor(Qt::ClosedHandCursor);}}
    void mouseMoveEvent(QMouseEvent*e)override{if(!drag_)return;auto d=e->pos()-last_;last_=e->pos();yaw_+=d.x()*.010;pitch_=qBound(-1.22,pitch_+d.y()*.009,1.22);update();}
    void mouseReleaseEvent(QMouseEvent*e)override{if(e->button()==Qt::LeftButton){drag_=false;setCursor(Qt::OpenHandCursor);}}
    void paintEvent(QPaintEvent*)override{
        QPainter p(this);p.setRenderHint(QPainter::Antialiasing);QLinearGradient bg(0,0,width(),height());bg.setColorAt(0,QColor("#102431"));bg.setColorAt(.65,QColor("#0c1725"));bg.setColorAt(1,QColor("#111b30"));p.fillRect(rect(),bg);if(!t_)return;
        const auto&t=*t_;const int rank=t.shape.size();p.setFont(uiFont(8,QFont::DemiBold));p.setPen(QColor("#9ab3c5"));p.drawText(QRect(11,4,width()-22,16),Qt::AlignVCenter,t.elements?"SPECIMEN PLATE    /    STORED GEOMETRY":"EMPTY TENSOR    /    0 STORED ELEMENTS");p.setPen(QPen(QColor("#2b4757"),1));p.drawLine(11,24,width()-11,24);
        const QRectF area(5,28,width()-10,qMax(46,height()-63));p.save();p.setClipRect(area);
        auto ext=[&](int back){if(rank<=back)return .22;return .48+std::log2(1.+double(t.shape[rank-1-back]));};
        const qreal max=qMax(ext(0),qMax(ext(1),ext(2)));const QVector3D h(float(ext(0)/max*1.35),float(ext(1)/max*1.35),float(ext(2)/max*1.35));
        auto rot=[&](QVector3D v){double x=std::cos(yaw_)*v.x()+std::sin(yaw_)*v.z(),z=-std::sin(yaw_)*v.x()+std::cos(yaw_)*v.z();return QVector3D(float(x),float(std::cos(pitch_)*v.y()-std::sin(pitch_)*z),float(std::sin(pitch_)*v.y()+std::cos(pitch_)*z));};
        auto map=[&](QVector3D v){return QVector3D(v.x()*h.x(),v.y()*h.y(),v.z()*h.z());};
        const qreal scale=qMin(area.width()*.206,area.height()*.28);const QPointF center=area.center()+QPointF(0,1);
        auto proj=[&](QVector3D v){auto r=rot(v);return center+QPointF(r.x()*scale,-r.y()*scale);};
        for(int a=-4;a<=4;++a){const qreal d=a*.58;p.setPen(QPen(QColor(74,121,138,a==0?90:40),.8));p.drawLine(proj(QVector3D(-2.4,-h.y()-.12,d)),proj(QVector3D(2.4,-h.y()-.12,d)));p.drawLine(proj(QVector3D(d,-h.y()-.12,-2.4)),proj(QVector3D(d,-h.y()-.12,2.4)));}
        QVector<QVector3D> v{{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
        constexpr int fi[6][4]={{0,1,2,3},{4,7,6,5},{0,4,5,1},{3,2,6,7},{0,3,7,4},{1,5,6,2}};
        struct Side{QPolygonF points;qreal depth;int f;};QVector<Side>surfaces;
        for(int f=0;f<6;++f){QPolygonF poly;qreal z=0;for(int j=0;j<4;++j){auto vertex=map(v[fi[f][j]]);poly<<proj(vertex);z+=rot(vertex).z();}surfaces<<Side{poly,z/4,f};}
        std::sort(surfaces.begin(),surfaces.end(),[](const Side&a,const Side&b){return a.depth<b.depth;});
        for(const auto&s:surfaces){auto poly=s.points;if(!t.elements){p.setBrush(Qt::NoBrush);p.setPen(QPen(QColor(134,170,185,132),1,Qt::DashLine));p.drawPolygon(poly);continue;}auto bounds=poly.boundingRect();const float lum[]={.58f,.91f,.64f,1.37f,.70f,1.02f};QColor color=shade(tone_,lum[s.f]);QLinearGradient g(bounds.topLeft(),bounds.bottomRight());g.setColorAt(0,color.lighter(130));g.setColorAt(1,color.darker(132));p.setBrush(g);p.setPen(QPen(color.lighter(164),1.0));p.drawPolygon(poly);
            // Etched measurement guides, intentionally bounded; no per-value or attention pattern is drawn.
            p.setPen(QPen(QColor(219,247,252,39),.65));for(int i=1;i<8;++i){qreal k=i/8.;p.drawLine(poly[0]*(1-k)+poly[1]*k,poly[3]*(1-k)+poly[2]*k);}for(int i=1;i<5;++i){qreal k=i/5.;p.drawLine(poly[0]*(1-k)+poly[3]*k,poly[1]*(1-k)+poly[2]*k);}}
        // Orientation gizmo uses actual axis IDs, not guessed semantic dimensions.
        if(area.width()>360){const QPointF origin(area.right()-36,area.bottom()-21);const QColor cc[]={QColor("#66dfce"),QColor("#8eaeff"),QColor("#efbd78")};const QVector3D axes[]={{1,0,0},{0,1,0},{0,0,1}};p.setFont(uiFont(7));for(int i=0;i<qMin(rank,3);++i){auto ax=rot(axes[i]);auto end=origin+QPointF(ax.x()*16,-ax.y()*16);p.setPen(QPen(cc[i],1.5));p.drawLine(origin,end);p.drawText(end+QPointF(1,-2),QString("d%1").arg(rank-1-i));}}
        p.restore();p.setPen(QColor("#92a9be"));p.setFont(uiFont(8));QString axes;for(int i=qMax(0,rank-3);i<rank;++i)axes+=QString("d%1: %2   ").arg(i).arg(t.shape[i]);if(axes.isEmpty())axes="SCALAR · no stored axes";QFontMetrics fm(p.font());p.drawText(QRect(11,height()-28,width()-22,14),Qt::AlignVCenter,fm.elidedText(axes,Qt::ElideRight,width()-22));p.setFont(uiFont(7));p.drawText(QRect(11,height()-15,width()-22,12),Qt::AlignVCenter,(rank>3?QString("LAST 3 OF %1 AXES  /  ").arg(rank):QString())+(t.elements?QString("LOG-COMPRESSED  /  GUIDE GRID, NOT VALUES"):QString("EMPTY OUTLINE  /  NO STORED VALUES")));
    }
};
}
void MainWindow::chooseTensorFocus(){
    if(!model_||selectedTensor_<0||model_->stale)return;
    const auto&m=*model_;const int start=selectedTensor_;const QString originalFilter=search_->text();const auto&initial=m.tensors[start];const auto&group=m.layers.constFind(initial.group).value();QVector<int> ids;
    for(int ix:group){const auto&t=m.tensors[ix];if(initial.expert>=0?(t.expert==initial.expert):(m.expertInterchange||t.role==initial.role))ids<<ix;}
    int ordinal=ids.indexOf(start);if(ordinal<0)return;const bool explicitSlot=initial.expert>=0;
    const QString foot=explicitSlot?(m.verifiedArchive?"Verified archive role family":"Stored names with the same explicit expert slot"):(m.expertInterchange?"Standalone interchange role family; archive identity unchecked":"Same stored role in this group; no individual slot inferred");
    QDialog d(this);d.setWindowTitle("WeightLab · Tensor Focus");d.setAccessibleName("Tensor Focus");auto*layout=new QVBoxLayout(&d);layout->setContentsMargins(14,10,14,10);layout->setSpacing(5);
    layout->addWidget(label("TENSOR FOCUS   /   DESCRIPTOR PROVENANCE","eyebrow"));auto*title=label((m.expertInterchange?QString("Standalone expert tensors"):m.groupLabel(initial.group))+(explicitSlot?QString("   /   Expert %1").arg(initial.expert):"   /   "+initial.role),"hero");layout->addWidget(title);
    auto*name=label("","neutralBadge");name->setAccessibleName("Focused tensor name");name->setTextInteractionFlags(Qt::TextSelectableByMouse);name->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);layout->addWidget(name);auto*plate=new TensorPlate;layout->addWidget(plate,1);
    auto*meta=label("","small");meta->setAccessibleName("Focused stored geometry and provenance");meta->setWordWrap(true);meta->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);layout->addWidget(meta);
    auto*origin=label(foot,"muted");origin->setWordWrap(true);layout->addWidget(origin);auto*row=new QHBoxLayout;auto*prev=button("‹");prev->setAccessibleName("Previous focus peer");auto*peer=new QComboBox;peer->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);peer->setMinimumContentsLength(10);peer->setAccessibleName("Tensor focus peers");auto*next=button("›");next->setAccessibleName("Next focus peer");row->addWidget(prev);row->addWidget(peer,1);row->addWidget(next);layout->addLayout(row);
    auto*actions=new QHBoxLayout;auto*copy=button("Copy provenance");auto*reset=button("Fit");reset->setAccessibleName("Reset focused geometry");auto*keep=button("Keep selection");auto*back=button("Back to model","primary");back->setAccessibleName("Back to previous model view");actions->addWidget(copy);actions->addWidget(reset);actions->addStretch();actions->addWidget(keep);actions->addWidget(back);layout->addLayout(actions);
    auto select=[&](int n){if(n<0||n>=ids.size())return;ordinal=n;int ti=ids[n];if(!search_->text().isEmpty()&&!hierarchyMatches_.value(m.tensors[ti].group).contains(ti))search_->clear();if(ti!=selectedTensor_)selectTensor(ti);if(m.stale){d.reject();return;}const auto&t=m.tensors[ti];QJsonObject rec=focusRecord(m,t);
        name->setToolTip(t.name);name->setText(t.name);plate->display(t);const QString peak=shapeString(t.shape);meta->setText(QString("%1  ·  %2  ·  %3 stored bytes\n%4   /   [%5, %6) bytes").arg(t.dtype,peak).arg(t.bytes).arg(rec["sourceFile"].toString()).arg(t.offset).arg(t.offset+t.bytes));meta->setToolTip(t.roleEvidence);
        QSignalBlocker quiet(peer);const int first=n/32*32;peer->clear();for(int j=first;j<qMin(first+32,ids.size());++j){const auto&tt=m.tensors[ids[j]];QString display=QString("%1 / %2   ·   %3").arg(j+1).arg(ids.size()).arg(tt.name.section('.',-4));peer->addItem(display,j);peer->setItemData(peer->count()-1,tt.name,Qt::ToolTipRole);}peer->setCurrentIndex(n-first);prev->setEnabled(n>0);next->setEnabled(n+1<ids.size());};
    connect(peer,QOverload<int>::of(&QComboBox::activated),&d,[&](int i){select(peer->itemData(i).toInt());});connect(prev,&QPushButton::clicked,&d,[&]{select(ordinal-1);});connect(next,&QPushButton::clicked,&d,[&]{select(ordinal+1);});connect(reset,&QPushButton::clicked,plate,[=]{plate->reset();});
    connect(copy,&QPushButton::clicked,&d,[&]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(focusRecord(m,m.tensors[ids[ordinal]])).toJson(QJsonDocument::Indented)));});
    keep->setToolTip("Keep the inspected peer. If the earlier search hid it, the hierarchy is left unfiltered.");back->setToolTip("Restore the tensor, hierarchy filter and original model camera.");bool persist=false;connect(keep,&QPushButton::clicked,&d,[&]{persist=true;d.accept();});connect(back,&QPushButton::clicked,&d,&QDialog::reject);
    select(ordinal);auto screen=QGuiApplication::primaryScreen();auto size=screen?screen->availableGeometry().size():QSize(880,660);d.resize(qMin(860,size.width()-40),qMin(600,size.height()-55));d.exec();
    if(!persist){if(search_->text()!=originalFilter)search_->setText(originalFilter);if(selectedTensor_!=start)selectTensor(start);}
}
