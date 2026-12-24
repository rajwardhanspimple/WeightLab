// Optional native QtTest keyboard witness using actual original model or a local synthetic fixture.
#include "studio.hpp"
#include <QtTest/QTest>
#include <QtWidgets/QShortcut>
#include <QtWidgets/QSplitter>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){
    QApplication a(argc,argv);installTheme(a);auto args=a.arguments();if(args.size()!=2)return 2;
    try{MainWindow w;w.resize(1280,740);w.show();require(w.openModel(args[1],false),"Cannot open actual local model");QTest::qWait(120);w.activateWindow();w.viewport()->setFocus();QTest::qWait(120);w.selectTensor(0);
        auto*split=w.findChild<QSplitter*>();auto*shortcut=w.findChild<QShortcut*>("canvasFocusShortcut");require(split&&shortcut&&shortcut->key()==QKeySequence("Alt+5"),"Stable focus shortcut absent");split->setSizes({231,716,305});QTest::qWait(70);auto original=split->sizes();auto camera=w.viewport()->camera();const auto selected=w.selectedTensor();
        QPushButton*toggle=nullptr;for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Toggle full atlas focus")toggle=b;require(toggle,"Focus toggle missing");
        auto key=[&]{w.raise();w.activateWindow();w.viewport()->setFocus();QTest::qWait(120);QTest::keyClick(w.viewport(),Qt::Key_5,Qt::AltModifier);QTest::qWait(130);};
        key();require(toggle->isChecked()&&w.selectedTensor()==selected&&shortcut->key()==QKeySequence("Alt+5"),"Alt+5 failed to enter focus");
        QPushButton*actions=nullptr;for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Focused atlas local actions")actions=b;require(actions&&actions->isVisible(),"Focused actual actions hidden");QTimer::singleShot(100,&a,[&]{if(auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget()))d->reject();});actions->click();QTest::qWait(100);
        w.resize(912,512);QTest::qWait(100);w.resize(1280,740);QTest::qWait(100);key();require(!toggle->isChecked()&&split->sizes()==original&&w.selectedTensor()==selected&&w.viewport()->camera().yaw==camera.yaw&&w.viewport()->camera().zoom==camera.zoom,"Alt+5 failed after modal/resize or prior split was lost");
        w.resize(912,512);QTest::qWait(100);key();require(toggle->isChecked(),"Alt+5 failed to enter narrow focus");key();require(!toggle->isChecked()&&w.selectedTensor()==selected,"Alt+5 failed to restore narrow panels");std::cout<<"Actual Alt+5 enter, exit after modal and resize, narrow enter/exit; selection, camera and exact wide split retained.\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
