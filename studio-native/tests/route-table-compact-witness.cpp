// Optional actual native rank table control. Pass a previously measured local route trial receipt.
#include "studio.hpp"
#include "engines/routing/route-field.hpp"
#include <QtCore/QFile>
#include <QtWidgets/QTableWidget>
#include <QtWidgets/QSpinBox>
#include <QtWidgets/QScrollArea>
#include <QtWidgets/QHeaderView>
#include <QtWidgets/QPushButton>
#include <QtGui/QClipboard>
#include <QtGui/QScreen>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){QApplication app(argc,argv);installTheme(app);if(app.arguments().size()!=2)return 2;try{QFile f(app.arguments()[1]);require(f.open(QIODevice::ReadOnly),"Local measured receipt required");const auto r=QJsonDocument::fromJson(f.readAll()).object();RouteField field(r);const bool small=app.primaryScreen()->availableGeometry().height()<360;bool good=false;
 QTimer::singleShot(150,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;QPushButton*mode=nullptr,*prev=nullptr,*copy=nullptr;for(auto*w:d->findChildren<QPushButton*>()){if(w->accessibleName()=="Switch route field table or 3D")mode=w;if(w->accessibleName()==QString("Previous %1 route slots").arg(small?4:8))prev=w;if(w->text()=="Copy selected route")copy=w;}QSpinBox*layer=nullptr,*slot=nullptr;for(auto*w:d->findChildren<QSpinBox*>()){if(w->accessibleName()=="Exact route decoder layer")layer=w;if(w->accessibleName()=="Exact route expert slot")slot=w;}auto*t=d->findChild<QTableWidget*>();auto*scroll=d->findChild<QScrollArea*>();if(mode&&prev&&copy&&layer&&slot&&t&&scroll){mode->click();layer->setValue(23);slot->setValue(31);app.processEvents();scroll->ensureWidgetVisible(t,0,0);app.processEvents();const int cols=small?4:8;auto cell=t->item(5,cols-1);bool fit=cell&&t->columnCount()==cols&&t->horizontalHeader()->sectionSize(cols-1)>=t->fontMetrics().horizontalAdvance(cell->text())+10&&t->viewport()->rect().contains(t->visualItemRect(cell))&&cell->toolTip().contains("expert 31");copy->click();auto expected=field.tile(3,0,23,31);bool exact=QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object()==expected;prev->click();app.processEvents();good=fit&&exact&&slot->value()==31-cols&&t->horizontalHeaderItem(cols-1)->text()==QString("E%1").arg(31-cols);}d->reject();});showTokenRouteField(r);require(good,"Compact exact table width, active last-slot bounds, previous bank and copy");std::cout<<"Actual route table: full rank text, visible last slot, correct prior expert bank and exact copied receipt.\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
