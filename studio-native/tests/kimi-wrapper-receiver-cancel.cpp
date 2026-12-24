#include "core.hpp"
#include <QtCore/QCoreApplication>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){QCoreApplication app(argc,argv);const auto a=app.arguments();if(a.size()!=9)return 2;try{bool reached=false,refused=false;try{(void)studyKimiWrapperReceiver(a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],{39,418,31551},false,[&](const QString&s,U64,U64){if(s.startsWith("Forward decoder 2 / 24")){reached=true;return false;}return true;});}catch(const std::exception&){refused=true;}require(reached&&refused,"Actual cancellation did not interrupt a complete live causal forward");std::cout<<"Actual second-layer cancellation after source authentication; no returned partial receipt.\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
