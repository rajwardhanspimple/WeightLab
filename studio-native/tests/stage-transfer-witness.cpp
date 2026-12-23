// QA-only adapter for comparing complete staged bytes, never shipped in Studio.
#include "core.hpp"
#include <iostream>
int main(int argc,char**argv){QCoreApplication app(argc,argv);auto a=app.arguments();if(a.size()!=7)return 2;try{bool ok=false;int slot=a[4].toInt(&ok);wl::require(ok,"Integer slot required");auto r=wl::transferExpert(a[1],a[2],wl::readBinding(a[3]),slot,a[5],a[6]);std::cout<<QJsonDocument(r.json()).toJson().toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
