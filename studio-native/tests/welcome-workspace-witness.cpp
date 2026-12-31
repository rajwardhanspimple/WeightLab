#include "studio.hpp"
#include <QtWidgets/QStyleOptionButton>
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QDialogButtonBox>
#include <QtGui/QMouseEvent>
#include <QtWidgets/QScrollArea>
#include <iostream>
using namespace wl;
void assertTest(bool v,const QString&s){if(!v)throw Error(s);}
#include "checks/app/welcome-tests.inc"
int main(int argc,char**argv){QApplication app(argc,argv);installTheme(app);auto args=app.arguments();if(args.size()!=3)return 2;try{QTimer::singleShot(20000,&app,[]{qFatal("Welcome witness timed out");});verifyWelcomeWorkspace(app,QDir(args[1]),args[2]);std::cout<<"Native welcome proof passed.\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
