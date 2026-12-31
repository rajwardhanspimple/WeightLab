// Optional real-source cancellation control, no partial report or original mutation.
#include "engines/kimi/source/kimi-preflight.hpp"
#include <iostream>
using namespace wl;
int main(int argc,char**argv){QCoreApplication a(argc,argv);auto v=a.arguments();if(v.size()!=6)return 2;try{
    auto before=hashFile(v[1]),original=hashFile(v[5]);bool reached=false,stopped=false;
    try{(void)probeKimiUnitResidual(v[1],v[2],v[3],v[4],v[5],{},{},[&](const QString&phase,U64 done,U64){if(phase.contains("shared down")&&phase.contains("Residual vector")&&done>0){reached=true;return false;}return true;});}catch(const std::exception&e){stopped=QString::fromUtf8(e.what()).contains("Cancelled");}
    require(reached&&stopped&&before==hashFile(v[1])&&original==hashFile(v[5]),"Real residual cancellation or source immutability failed");std::cout<<"Cancelled after authenticated original shared-down work started; no returned report, both source files unchanged.\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
