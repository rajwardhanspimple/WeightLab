// Optional genuine local original range test for atomic late collision and cancellation.
// No original data is bundled. Arguments: INDEX CONFIG HEADER RANGE NEW_DIRECTORY
#include "engines/kimi/source/kimi-preflight.hpp"
#include <iostream>
using namespace wl;
int main(int argc,char**argv){
    QCoreApplication a(argc,argv);auto v=a.arguments();if(v.size()!=6||!QFileInfo(v[5]).isDir())return 2;
    try{auto cat=readCatalog(v[1]);auto meta=readKimiMetadata(cat,v[2],v[3]);auto region=readKimiRegion(cat,meta,v[4]);QDir dir(v[5]);auto path=dir.filePath("late.moex");require(!QFileInfo::exists(path),"Control destination already exists");
        bool installed=false,refused=false;try{exportKimiCapsule(region,path,[&](const QString&phase,U64,U64){if(phase=="Committing new Kimi capsule"){QFile f(path);require(f.open(QIODevice::WriteOnly|QIODevice::NewOnly)&&f.write("late occupant")==13,"Could not install late occupant");installed=true;}return true;});}catch(const std::exception&e){refused=QString::fromUtf8(e.what()).contains("Destination appeared");}
        QFile late(path);require(installed&&refused&&late.open(QIODevice::ReadOnly)&&late.readAll()=="late occupant","Late destination was not preserved");
        auto cancelled=dir.filePath("cancelled.moex");bool stopped=false;try{exportKimiCapsule(region,cancelled,[&](const QString&phase,U64 done,U64){return !(phase=="Staging a new Kimi capsule"&&done>0);});}catch(const std::exception&e){stopped=QString::fromUtf8(e.what()).contains("Cancelled");}
        require(stopped&&!QFileInfo::exists(cancelled)&&dir.entryList({".weightlab-kimi-v4-*"},QDir::Files|QDir::Hidden).isEmpty(),"Cancelled or colliding v4 stage left an output/temp file");std::cout<<"Genuine late arrival preserved; actual staged cancellation removes temp and returns no result.\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
