#include "transfer-review.hpp"
#include <QtWidgets/QApplication>
#include <QtWidgets/QVBoxLayout>
#include <QtWidgets/QHBoxLayout>
#include <QtWidgets/QLabel>
#include <QtWidgets/QFrame>
#include <QtWidgets/QTableWidget>
#include <QtWidgets/QHeaderView>
#include <QtWidgets/QGridLayout>
#include <QtWidgets/QDialogButtonBox>
#include <QtWidgets/QPushButton>
#include <QtWidgets/QCheckBox>
#include <QtGui/QClipboard>
#include <QtGui/QScreen>
#include <QtGui/QWindow>
#include <QtWidgets/QScrollArea>
namespace wl {
TransferReview::TransferReview(const TransferPlan&p,const QString&archiveName,const QString&targetName,QWidget*parent):QDialog(parent){
    setWindowTitle("WeightLab · Transfer review");setAccessibleName("Expert transfer review");
    auto*screen=parent&&parent->windowHandle()?parent->windowHandle()->screen():QGuiApplication::primaryScreen();QSize e=screen?screen->availableGeometry().size():QSize();if(e.isEmpty()&&screen)e=screen->geometry().size();if(e.isEmpty())e=QSize(800,600);if(parent&&parent->isVisible())e=e.boundedTo(parent->size());
    const int wantedW=qMax(1,qMin(750,e.width()-20)),wantedH=qMax(1,qMin(515,e.height()-44));
    auto*lay=new QVBoxLayout(this);lay->setContentsMargins(12,9,12,9);lay->setSpacing(5);
    auto*head=new QHBoxLayout;auto*tag=new QLabel("TRANSFER LAB   /   01");tag->setObjectName("eyebrow");head->addWidget(tag);head->addStretch();
    auto*state=new QLabel(!p.allowed?"BLOCKED":!p.widthMapping.isEmpty()?"EXACT CHANNEL MAP":p.sourcePrecision!=p.targetPrecision?"NUMERIC CONVERSION":"EXACT BYTE PLAN");state->setObjectName(p.allowed?"badge":"neutralBadge");head->addWidget(state);lay->addLayout(head);
    auto*title=new QLabel(p.allowed?"Review expert transfer":"No valid transfer for these files");title->setObjectName("hero");title->setWordWrap(true);lay->addWidget(title);
    auto*scroll=new QScrollArea;scroll->setAccessibleName("Transfer evidence");scroll->setWidgetResizable(true);scroll->setMinimumHeight(84);scroll->setFrameShape(QFrame::NoFrame);scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto*panel=new QWidget;auto*details=new QVBoxLayout(panel);details->setContentsMargins(2,2,5,2);details->setSpacing(7);scroll->setWidget(panel);lay->addWidget(scroll,1);
    auto*route=new QFrame;route->setObjectName("panel");auto*row=new QHBoxLayout(route);
    auto endpoint=[&](QString kicker,const QString&name,int slot){auto*v=new QVBoxLayout;auto*k=new QLabel(kicker);k->setObjectName("eyebrow");v->addWidget(k);
       auto*n=new QLabel(name);n->setTextFormat(Qt::PlainText);n->setWordWrap(true);n->setToolTip(name);v->addWidget(n);
       auto*s=new QLabel(QString("Expert %1").arg(slot));s->setObjectName("muted");v->addWidget(s);return v;};
    row->addLayout(endpoint("FROM  /  MOEX",archiveName,p.from),1);auto*arrow=new QLabel("→");arrow->setObjectName("hero");row->addWidget(arrow);
    row->addLayout(endpoint("TO  /  CHECKPOINT COPY",targetName,p.to),1);details->addWidget(route);
    auto pairRows=p.widthMapping["foldedPairs"].toArray();if(!pairRows.isEmpty()){QStringList pairs;for(int i=0;i<qMin(6,pairRows.size());i++){auto x=pairRows[i].toObject();pairs<<QString("%1 + %2").arg(x["retainedSource"].toInt()).arg(x["mergedSource"].toInt());}auto*pairLabel=new QLabel(QString("Folded source channels (%1): %2%3").arg(pairRows.size()).arg(pairs.join(", "),pairRows.size()>6?" · full list in Copy plan JSON":""));pairLabel->setAccessibleName("Folded source channels");pairLabel->setWordWrap(true);details->addWidget(pairLabel);}
    auto*description=new QLabel(p.reason);description->setTextFormat(Qt::PlainText);description->setWordWrap(true);details->addWidget(description);
    auto*stats=new QLabel(QString("%1 planned    ·    %2 protected    ·    %3").arg(humanBytes(p.plannedBytes),humanBytes(p.protectedBytes),p.verdict));
    stats->setObjectName("muted");stats->setWordWrap(true);details->addWidget(stats);
    if(!p.differences.isEmpty()){auto*d=new QLabel("Binding differences: "+p.differences.join(", "));d->setWordWrap(true);details->addWidget(d);}
    auto*table=new QTableWidget(p.ranges.size(),4);table->setAccessibleName("Planned expert ranges");table->setHorizontalHeaderLabels({"Projection","Precision","Bytes","Will change?"});
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);table->setSelectionBehavior(QAbstractItemView::SelectRows);table->setAlternatingRowColors(true);
    table->verticalHeader()->hide();table->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);table->horizontalHeader()->setSectionResizeMode(0,QHeaderView::Stretch);
    for(int i=0;i<p.ranges.size();i++){auto r=p.ranges[i];QStringList values{r.role,r.dtype,QString::number(r.length),r.before==r.after?"No · same bytes":"Yes"};for(int col=0;col<values.size();col++){auto*item=new QTableWidgetItem(values[col]);item->setToolTip(QString("Offset %1\nBefore: %2\nAfter: %3").arg(r.offset).arg(r.before,r.after));table->setItem(i,col,item);}}
    if(!p.ranges.empty()){table->setMinimumHeight(120);details->addWidget(table,1);}else{table->setParent(panel);table->hide();details->addStretch();}
    auto*note=new QLabel("Only a source slot already witnessed in this target can be cloned. No foreign expert or router adaptation. Neither input is modified.");note->setWordWrap(true);note->setObjectName("small");details->addWidget(note);
    if(p.sharded&&p.allowed){
        copyUntouched_=new QCheckBox("Copy untouched shards independently (avoid hard links to source files)");
        copyUntouched_->setObjectName("copyUntouchedShards");
        copyUntouched_->setChecked(p.copyUntouchedShards);
        copyUntouched_->setToolTip("When unchecked, untouched shards are hard-linked to the source checkpoint; external in-place edits to linked output shards will also mutate the source files.");
        details->addWidget(copyUntouched_);
    }
    auto*actions=new QGridLayout;actions->setContentsMargins(0,0,0,0);actions->setHorizontalSpacing(5);actions->setVerticalSpacing(3);
    auto*report=new QPushButton("Copy plan JSON");auto*close=new QPushButton("Close");auto*stage=new QPushButton("Stage new checkpoint…");stage->setObjectName("stageTransfer");stage->setEnabled(p.allowed);stage->setToolTip("Revalidate both inputs, then write a new file only.");stage->setAutoDefault(false);report->setAutoDefault(false);close->setAutoDefault(false);
    connect(report,&QPushButton::clicked,this,[p]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(p.json()).toJson(QJsonDocument::Indented)));});connect(close,&QPushButton::clicked,this,&QDialog::reject);connect(stage,&QPushButton::clicked,this,&QDialog::accept);
    const int available=wantedW-24;const int rowWidth=stage->sizeHint().width()+report->sizeHint().width()+close->sizeHint().width()+10;
    if(rowWidth<=available){actions->addWidget(stage,0,0);actions->addWidget(report,0,1);actions->addWidget(close,0,2);}
    else{actions->addWidget(stage,0,0,1,2);actions->addWidget(report,1,0);actions->addWidget(close,1,1);}
    if(tag->sizeHint().width()+state->sizeHint().width()+14>available)tag->hide();
    if(wantedH<300){title->hide();scroll->setMinimumHeight(45);}
    lay->addLayout(actions);resize(wantedW,wantedH);
}
bool TransferReview::copyUntouchedShards()const{return copyUntouched_&&copyUntouched_->isChecked();}
}
