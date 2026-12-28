// Inside namespace wl. Each hit target is the projected face actually painted.
class BinaryPlates final : public QWidget {
    QVector<QPolygonF> faces;
    int cursor=0;
public:
    QByteArray original,bytes;
    bool editable=false;
    std::function<void()> changed;
    explicit BinaryPlates(QWidget*parent):QWidget(parent){
        setMinimumSize(440,260);
        setFocusPolicy(Qt::StrongFocus);
        setAccessibleName("Binary tensor page. Arrow keys move. Space flips a bit.");
    }
    void toggle(int i){
        if(i<0 || i>=8*bytes.size())return;
        cursor=i;
        if(editable)bytes[i/8]=char(quint8(bytes.at(i/8))^(128>>(i%8)));
        changed();
        update();
    }
protected:
    void paintEvent(QPaintEvent*)override{
        QPainter p(this);
        p.fillRect(rect(),QColor("#091321"));
        p.setRenderHint(QPainter::Antialiasing);
        faces.clear();
        const double dx=(width()-124)/8.,dy=(height()-24)/8.;
        auto font=p.font();font.setBold(true);font.setPixelSize(qBound(12,int(dy*.44),24));p.setFont(font);
        for(int row=0;row<bytes.size();++row){
            const double x=78+(7-row)*3,y=8+row*dy;
            p.setPen(QColor("#a1bcd6"));
            p.drawText(QRectF(1,y,x-6,dy),Qt::AlignCenter,QString("+%1").arg(row));
            for(int col=0;col<8;++col){
                const int i=row*8+col,mask=128>>col;
                const bool on=bytes.at(row)&mask,dirty=(bytes.at(row)^original.at(row))&mask;
                const QColor accent(dirty?"#ffc565":on?"#5bf7df":"#85b0dc");
                const double left=x+col*dx;
                QPolygonF face;
                face<<QPointF(left+7,y)<<QPointF(left+dx-1,y)
                    <<QPointF(left+dx-7,y+dy-8)<<QPointF(left+1,y+dy-8);
                faces.append(face);
                p.setPen(Qt::NoPen);p.setBrush(accent.darker(330));p.drawPolygon(face.translated(0,4));
                p.setPen(QPen(accent,hasFocus()&&cursor==i?3:1));
                p.setBrush(QColor(dirty?"#593c22":on?"#114848":"#11263d"));p.drawPolygon(face);
                p.drawText(face.boundingRect(),Qt::AlignCenter,on?"1":"0");
            }
        }
    }
    void mousePressEvent(QMouseEvent*e)override{
        if(e->button()!=Qt::LeftButton)return;
        for(int i=0;i<faces.size();++i)if(faces[i].containsPoint(e->pos(),Qt::OddEvenFill)){toggle(i);break;}
    }
    void keyPressEvent(QKeyEvent*e)override{
        if(bytes.isEmpty())return;
        if(e->key()==Qt::Key_Space){if(!e->isAutoRepeat())toggle(cursor);return;}
        const int delta=e->key()==Qt::Key_Left?-1:e->key()==Qt::Key_Right?1:
            e->key()==Qt::Key_Up?-8:e->key()==Qt::Key_Down?8:0;
        if(!delta){QWidget::keyPressEvent(e);return;}
        cursor=qBound(0,cursor+delta,bytes.size()*8-1);update();
    }
    void resetCursor(){cursor=0;}
    friend BinaryPage inspectBinaryPage(QWidget*,const Model&,int,int,BinaryPage);
};

class BinaryStackDialog final : public QDialog {
    bool closing_=false;
public:
    std::function<bool()> canDiscard;
    explicit BinaryStackDialog(QWidget*parent):QDialog(parent){}
    void reject()override{
        if(!closing_ && canDiscard && !canDiscard())return;
        QDialog::reject();
    }
protected:
    void closeEvent(QCloseEvent*e)override{
        if(!closing_ && canDiscard && !canDiscard()){e->ignore();return;}
        closing_=true;
        QDialog::closeEvent(e);
        closing_=false;
    }
};

BinaryPage inspectBinaryPage(QWidget*parent,const Model&m,int layer,int tensor,BinaryPage page){
    if(!m.layers.contains(layer)||m.layers[layer].isEmpty()||m.format!="SafeTensors"||
        !m.shards.isEmpty()||m.expertInterchange||m.stale){
        QMessageBox::information(parent,"Binary stack","Select a layer in a single local SafeTensors checkpoint.");
        return {};
    }
    BinaryStackDialog dlg(parent);dlg.resize(790,570);
    dlg.setWindowTitle("Binary stack · "+m.groupLabel(layer));
    auto*layout=new QVBoxLayout(&dlg);
    auto*pick=new QComboBox(&dlg);
    pick->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    pick->setAccessibleName("Tensor in selected layer");
    for(int i:m.layers[layer])if(m.tensors[i].bytes)pick->addItem(m.tensors[i].name,i);
    if(!pick->count())return {};
    pick->setCurrentIndex(qMax(0,pick->findData(tensor)));
    layout->addWidget(pick);
    auto*info=new QLabel(&dlg);info->setWordWrap(true);layout->addWidget(info);
    auto*planes=new BinaryPlates(&dlg);layout->addWidget(planes,1);
    dlg.canDiscard=[&]{
        if(planes->bytes==planes->original)return true;
        return QMessageBox::question(
            &dlg,
            "Discard unsaved bit edits?",
            "You have unsaved bit edits on this binary page. Discard them and close?",
            QMessageBox::Discard|QMessageBox::Cancel,
            QMessageBox::Cancel
        )==QMessageBox::Discard;
    };
    auto*nav=new QHBoxLayout;layout->addLayout(nav);
    auto*offset=new QLineEdit("0",&dlg);offset->setAccessibleName("Tensor byte offset");offset->setMaximumWidth(116);
    auto add=[&](QString title){
        auto*b=new QPushButton(title,&dlg);b->setAutoDefault(false);nav->addWidget(b);return b;
    };
    auto*prev=add("Previous");nav->addWidget(offset);auto*jump=add("Go");auto*next=add("Next");
    nav->addStretch();auto*reset=add("Reset");auto*save=add("Save copy…");auto*close=add("Close");
    planes->changed=[&]{
        const auto&t=m.tensors[page.index];
        const bool dirty=planes->bytes!=planes->original;
        pick->setEnabled(!dirty);offset->setEnabled(!dirty);jump->setEnabled(!dirty);
        prev->setEnabled(!dirty && page.start>0);
        next->setEnabled(!dirty && t.bytes-page.start>8);
        reset->setEnabled(dirty);save->setEnabled(dirty && planes->editable);
        info->setText(QString("%1   ·   Bytes %2–%3 of %4   ·   %5   →   %6\n%7")
            .arg(t.dtype).arg(page.start).arg(page.start+U64(planes->bytes.size())-1).arg(t.bytes)
            .arg(QString::fromLatin1(planes->original.toHex(' ')),QString::fromLatin1(planes->bytes.toHex(' ')),
            !planes->editable?"Read only":dirty?"Save this page to a new checkpoint or reset before moving.":"Click a digit to flip a bit. Most significant bit first."));
    };
    auto showPage=[&](U64 address){
        const int index=pick->currentData().toInt();
        if(address>=m.tensors[index].bytes){offset->setText(QString::number(page.start));return;}
        try{
            const U64 start=address-address%8;
            page.before=binaryPageBytes(m,index,start);
            page.start=start;page.index=index;
            planes->original=planes->bytes=page.before;
            planes->editable=binaryWritable(m,m.tensors[index]);
            planes->resetCursor();planes->changed();planes->update();
            offset->setText(QString::number(page.start));
        }catch(const std::exception&e){
            QMessageBox::warning(parent,"Cannot read tensor",QString::fromUtf8(e.what()));dlg.reject();
        }
    };
    QObject::connect(pick,QOverload<int>::of(&QComboBox::currentIndexChanged),&dlg,[&]{showPage(0);});
    QObject::connect(prev,&QPushButton::clicked,&dlg,[&]{showPage(page.start-8);});
    QObject::connect(next,&QPushButton::clicked,&dlg,[&]{showPage(page.start+8);});
    QObject::connect(jump,&QPushButton::clicked,&dlg,[&]{
        bool ok=false;auto n=offset->text().toULongLong(&ok);showPage(ok?n:page.start);
    });
    QObject::connect(offset,&QLineEdit::returnPressed,jump,&QPushButton::click);
    QObject::connect(reset,&QPushButton::clicked,&dlg,[&]{showPage(page.start);});
    QObject::connect(close,&QPushButton::clicked,&dlg,&QDialog::reject);
    QObject::connect(save,&QPushButton::clicked,&dlg,[&]{
        const auto path=QFileDialog::getSaveFileName(&dlg,"Save edited copy to a new path",QString(),"SafeTensors (*.safetensors)");
        if(path.isEmpty())return;
        page.destination=path;page.after=planes->bytes;dlg.accept();
    });
    if(page.index<0)showPage(0);
    else{
        planes->original=page.before;
        planes->bytes=page.after;
        planes->editable=binaryWritable(m,m.tensors[page.index]);
        offset->setText(QString::number(page.start));
        planes->changed();
    }
    if(page.index<0 || dlg.exec()!=QDialog::Accepted)return {};
    return page;
}
