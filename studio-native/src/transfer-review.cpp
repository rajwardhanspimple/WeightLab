#include "transfer-review.hpp"
#include <QtWidgets/QApplication>
#include <QtWidgets/QVBoxLayout>
#include <QtWidgets/QHBoxLayout>
#include <QtWidgets/QLabel>
#include <QtWidgets/QFrame>
#include <QtWidgets/QTableWidget>
#include <QtWidgets/QHeaderView>
#include <QtWidgets/QDialogButtonBox>
#include <QtWidgets/QPushButton>
#include <QtGui/QClipboard>
#include <QtGui/QScreen>
#include <QtWidgets/QScrollArea>
namespace wl {
TransferReview::TransferReview(const TransferPlan&p,const QString&archiveName,const QString&targetName,QWidget*parent):QDialog(parent){
    setWindowTitle("WeightLab · Transfer review");setAccessibleName("Expert transfer review");
    auto*lay=new QVBoxLayout(this);lay->setContentsMargins(12,9,12,9);lay->setSpacing(5);
    auto*head=new QHBoxLayout;auto*tag=new QLabel("TRANSFER LAB   /   01");tag->setObjectName("eyebrow");head->addWidget(tag);head->addStretch();
    auto*state=new QLabel(!p.allowed?"BLOCKED":!p.widthMapping.isEmpty()?"EXACT CHANNEL MAP":p.sourcePrecision!=p.targetPrecision?"NUMERIC CONVERSION":"EXACT BYTE PLAN");state->setObjectName(p.allowed?"badge":"neutralBadge");head->addWidget(state);lay->addLayout(head);
    auto*title=new QLabel(p.allowed?"Review expert transfer":"No valid transfer for these files");title->setObjectName("hero");lay->addWidget(title);
    auto*scroll=new QScrollArea;scroll->setAccessibleName("Transfer evidence");scroll->setWidgetResizable(true);scroll->setMinimumHeight(84);scroll->setFrameShape(QFrame::NoFrame);scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto*panel=new QWidget;auto*details=new QVBoxLayout(panel);details->setContentsMargins(2,2,5,2);details->setSpacing(7);scroll->setWidget(panel);lay->addWidget(scroll,1);
    auto*route=new QFrame;route->setObjectName("panel");auto*row=new QHBoxLayout(route);
    auto endpoint=[&](QString kicker,const QString&name,int slot){auto*v=new QVBoxLayout;auto*k=new QLabel(kicker);k->setObjectName("eyebrow");v->addWidget(k);
       auto*n=new QLabel(name);n->setTextFormat(Qt::PlainText);n->setWordWrap(true);n->setToolTip(name);v->addWidget(n);
       auto*s=new QLabel(QString("Expert %1").arg(slot));s->setObjectName("muted");v->addWidget(s);return v;};
    row->addLayout(endpoint("FROM  /  MOEX",archiveName,p.from),1);auto*arrow=new QLabel("→");arrow->setObjectName("hero");row->addWidget(arrow);
    row->addLayout(endpoint("TO  /  CHECKPOINT COPY",targetName,p.to),1);details->addWidget(route);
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
    auto*buttons=new QDialogButtonBox;auto*report=buttons->addButton("Copy plan JSON",QDialogButtonBox::ActionRole);
    connect(report,&QPushButton::clicked,this,[p]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(p.json()).toJson(QJsonDocument::Indented)));});
    auto*close=buttons->addButton(QDialogButtonBox::Close);connect(close,&QPushButton::clicked,this,&QDialog::reject);
    auto*stage=buttons->addButton("Stage new checkpoint…",QDialogButtonBox::AcceptRole);stage->setObjectName("stageTransfer");stage->setEnabled(p.allowed);stage->setToolTip("Revalidate both inputs, then write a new file only.");
    connect(stage,&QPushButton::clicked,this,&QDialog::accept);lay->addWidget(buttons);
    auto*screen=QGuiApplication::primaryScreen();QSize e=screen?screen->availableGeometry().size():QSize(1024,720);if(parent&&parent->isVisible())e=e.boundedTo(parent->size());resize(qMax(300,qMin(750,e.width()-20)),qMax(236,qMin(515,e.height()-44)));
}
}
