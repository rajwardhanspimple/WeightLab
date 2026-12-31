namespace {
class SourceGlyph final:public QWidget {
public:SourceGlyph(){setMinimumSize(120,80);setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);setAccessibleName("Illustration of stacked inspection planes, not loaded model data");}
protected:void paintEvent(QPaintEvent*)override{
    QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.fillRect(rect(),QColor("#0c1623"));const QRectF rr=rect().adjusted(8,5,-8,-20);const double u=qMin(rr.width()/5.2,rr.height()/4.4),cx=rr.center().x(),cy=rr.center().y();
    const auto Pt=[&](double x,double y){return QPointF(cx+x*u,cy+y*u);};QPen grid(QColor("#1b2b3c"),1);p.setPen(grid);for(int i=-2;i<=2;i++){p.drawLine(Pt(i*.8,1.5),Pt(i*.8+1.2,2.05));}
    for(int z=2;z>=0;--z){const double y=-1.22+z*.75;QPolygonF top;top<<Pt(-1.92,y)<<Pt(0,y-.82)<<Pt(1.92,y)<<Pt(0,y+.82);QPolygonF left;left<<top[0]<<top[3]<<Pt(0,y+1.04)<<Pt(-1.92,y+.22);QPolygonF right;right<<top[3]<<top[2]<<Pt(1.92,y+.22)<<Pt(0,y+1.04);
        p.setPen(QPen(QColor("#32546a"),1));p.setBrush(QColor(z==0?"#193b44":"#132a38"));p.drawPolygon(left);p.setBrush(QColor(z==0?"#12372f":"#11212f"));p.drawPolygon(right);p.setBrush(QColor(z==0?"#1a4c4d":"#1b3041"));p.setPen(QPen(QColor(z==0?"#72ddc6":"#3e647d"),1.4));p.drawPolygon(top);
        if(z==0){p.setPen(QPen(QColor("#447d83"),1));for(int c=-1;c<=1;++c)p.drawLine(Pt(c*.54-.78,y-.48),Pt(c*.54+.78,y+.18));}
    }p.setFont(uiFont(7));p.setPen(Muted);p.drawText(QRectF(4,height()-18,width()-8,16),Qt::AlignCenter,"SCHEMATIC · NOT LOADED DATA");
}
};
QWidget* welcomeCard(const QString&index,const QString&title,const QString&detail,const QString&action,const QString&accessible,std::function<void()>fn,bool primary=false){
    auto*card=new QFrame;card->setFrameShape(QFrame::NoFrame);card->setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Preferred);card->setStyleSheet("QFrame { background:#13202e; border:1px solid #31465a; border-radius:9px; } QLabel { border:0; background:transparent; }");
    auto*v=new QVBoxLayout(card);v->setContentsMargins(11,7,11,8);v->setSpacing(3);auto*k=label(index,"eyebrow");v->addWidget(k);auto*h=label(title,"section");h->setWordWrap(true);v->addWidget(h);auto*text=label(detail,"muted");text->setFont(uiFont(10));text->setWordWrap(true);v->addWidget(text);v->addStretch(1);auto*go=button(action,primary?"primary":nullptr);if(primary)go->setStyleSheet("QPushButton { background:#54dec7; color:#08241e; border:1px solid #67e7d1; border-radius:7px; padding:8px; font-weight:600; } QPushButton:hover { background:#75eed9; color:#08241e; } QPushButton:focus { border:2px solid #e3fff7; color:#08241e; }");go->setAccessibleName(accessible);go->setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Fixed);v->addWidget(go);QObject::connect(go,&QPushButton::clicked,card,[fn]{fn();});return card;
}
}
QWidget* MainWindow::makeWelcome(){
    auto*frame=new QFrame;frame->setObjectName("panel");auto*outer=new QVBoxLayout(frame);outer->setContentsMargins(8,7,8,7);outer->setSpacing(0);
    auto*scroll=new QScrollArea;scroll->setFrameShape(QFrame::NoFrame);scroll->setWidgetResizable(true);scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);scroll->setAccessibleName("Welcome and source choices");auto*paper=new QWidget;auto*column=new QVBoxLayout(paper);column->setContentsMargins(18,13,18,12);column->setSpacing(10);scroll->setWidget(paper);outer->addWidget(scroll,1);
    auto*eyebrow=label("WORKBENCH    /    LOCAL FIRST","eyebrow");column->addWidget(eyebrow);
    auto*hero=new QFrame;hero->setMaximumHeight(300);hero->setStyleSheet("QFrame { background:#0c1623; border:1px solid #293b4e; border-radius:9px; } QLabel {border:0; background:transparent;}");auto*row=new QHBoxLayout(hero);row->setContentsMargins(17,10,17,10);row->setSpacing(18);auto*intro=new QVBoxLayout;intro->setSpacing(4);
    auto*title=label("Your model, made visible.");title->setFont(uiFont(21,QFont::Bold));title->setWordWrap(true);intro->addWidget(title);
    auto*lead=label("Start with your actual files. Explore the stored architecture in 3D, or choose what evidence is available before performing any expert operation.","muted");lead->setWordWrap(true);intro->addWidget(lead);
    auto*safe=label("NO MODEL LOADED · NO GENERATED WEIGHTS","eyebrow");safe->setWordWrap(true);intro->addWidget(safe);row->addLayout(intro,2);auto*glyph=new SourceGlyph;row->addWidget(glyph,1);column->addWidget(hero,1);
    auto*cards=new QWidget;auto*grid=new QGridLayout(cards);grid->setContentsMargins(0,0,0,0);grid->setSpacing(7);grid->addWidget(welcomeCard("01  /  STORED WEIGHTS","Open a local model","SafeTensors, complete shard sets, GGUF and verified expert archives.","Open local file…","Welcome: open local model",[this]{chooseFile();},true),0,0);
    grid->addWidget(welcomeCard("02  /  METADATA ONLY","Browse an index","Explore named shard and layer membership without downloading or opening weight bytes.","Browse names only…","Welcome: browse index names only",[this]{chooseCatalog();}),0,1);
    grid->addWidget(welcomeCard("03  /  VERIFY EVIDENCE","Read an evaluation","Inspect recorded scores, comparable arms and their actual available provenance.","Open report…","Welcome: open evaluation report",[this]{auto path=QFileDialog::getOpenFileName(this,"Open recorded evaluation report",{},"Evaluation report (*.json)");if(path.isEmpty())return;try{showEvidenceDialog(readEvidence(path),this);}catch(const std::exception&e){fail(QString::fromUtf8(e.what()),true);}}),1,0);
    grid->addWidget(welcomeCard("04  /  LEARN OFFLINE","Workflow guide","Find exact prerequisites and whether a command reads, computes or writes.","Browse workflows…","Welcome: browse offline guide",[this]{showWorkflowGuide(this);}),1,1);
    column->addWidget(cards,0);column->addStretch(1);auto*foot=label("Only user-selected sources are opened. Architecture views represent stored tensors, not inferred token traffic. Ctrl+K  ·  All local actions.","small");foot->setWordWrap(true);column->addWidget(foot);return frame;
}
