// Optional Qt integration witness using an authorized local checkpoint/archive.
// Link with native sources except main.cpp; see TENSOR-FOCUS.md. Outputs new files only.
#include "studio.hpp"
#include <QtWidgets/QComboBox>
#include <QtWidgets/QDialog>
#include <QtGui/QClipboard>
#include <QtGui/QKeyEvent>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){QApplication app(argc,argv);if(argc!=4)return 2;installTheme(app);const auto args=app.arguments();QDir dir(args[3]);if(!dir.exists()||dir.exists("focus.png")||dir.exists("selections.json"))return 2;
    MainWindow w;w.show();w.resize(1092,550);if(!w.openModel(args[1],false))return 3;int start=-1;for(int i=0;i<w.model()->tensors.size();++i)if(w.model()->tensors[i].name==args[2])start=i;if(start<0)return 4;w.setMode(ViewMode::Exploded);w.selectTensor(start);app.processEvents();
    QKeyEvent turn(QEvent::KeyPress,Qt::Key_Left,Qt::NoModifier);app.sendEvent(w.viewport(),&turn);auto initialYaw=w.viewport()->yaw();QPushButton*go=nullptr;for(auto*x:w.findChildren<QPushButton*>())if(x->accessibleName()=="Focus selected tensor")go=x;if(!go||!go->isEnabled())return 5;
    QJsonArray copies;bool pass=false;int last=-1;
    QTimer::singleShot(0,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;d->resize(720,465);app.processEvents();
        QPushButton*copy=nullptr,*next=nullptr,*prev=nullptr,*keep=nullptr;QComboBox*box=nullptr;QWidget*plate=nullptr;for(auto*x:d->findChildren<QWidget*>()){if(x->accessibleName()=="Tensor focus peers")box=qobject_cast<QComboBox*>(x);if(x->accessibleName()=="Tensor geometry plate")plate=x;}
        for(auto*x:d->findChildren<QPushButton*>()){if(x->text()=="Copy provenance")copy=x;if(x->accessibleName()=="Previous focus peer")prev=x;if(x->accessibleName()=="Next focus peer")next=x;if(x->text()=="Keep selection")keep=x;}
        if(copy&&next&&prev&&keep&&plate&&box){while(prev->isEnabled())prev->click();do{app.processEvents();copy->click();auto record=QJsonDocument::fromJson(QApplication::clipboard()->text().toUtf8()).object();last=w.selectedTensor();auto*row=w.tree()->currentItem();if(last<0||!row||row->data(0,Qt::UserRole).toInt()!=last||record["tensor"]!=w.model()->tensors[last].name){d->reject();return;}copies<<record;if(!next->isEnabled())break;next->click();}while(copies.size()<50);
            auto before=plate->grab().toImage();QKeyEvent rotate(QEvent::KeyPress,Qt::Key_Right,Qt::NoModifier);app.sendEvent(plate,&rotate);app.processEvents();pass=before!=plate->grab().toImage()&&d->grab().save(dir.filePath("focus.png"));keep->click();}else d->reject();});go->click();app.processEvents();if(!pass||last<0||w.selectedTensor()!=last||w.viewport()->viewMode()!=ViewMode::Exploded||w.viewport()->yaw()!=initialYaw)return 6;QFile f(dir.filePath("selections.json"));if(!f.open(QIODevice::NewOnly|QIODevice::WriteOnly))return 7;f.write(QJsonDocument(copies).toJson());return 0;}
