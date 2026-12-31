// Optional actual-original source control: neither cancellation nor a late destination may leave a stage.
#include "engines/kimi/source/kimi-preflight.hpp"
#include <QtCore/QCoreApplication>
#include <QtCore/QDir>
#include <QtCore/QFile>
#include <QtCore/QTemporaryDir>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){
    QCoreApplication app(argc,argv);const auto a=app.arguments();if(a.size()!=6)return 2;
    try{QTemporaryDir temp;require(temp.isValid(),"Cannot create private test directory");auto exportOne=[&](QString path,const Progress&pg){return exportKimiWrapper(a[1],a[2],a[3],a[4],a[5],4,true,path,pg);};
        bool sawWrite=false,cancelled=false;const auto out=temp.filePath("cancel.moex");try{exportOne(out,[&](const QString&phase,U64 done,U64){if(phase=="Writing new external wrapper"&&done>64){sawWrite=true;return false;}return true;});}catch(const std::exception&){cancelled=true;}
        require(sawWrite&&cancelled&&!QFileInfo::exists(out)&&QDir(temp.path()).entryList(QDir::Files|QDir::Hidden).isEmpty(),"Cancellation left a stage or output");
        const auto race=temp.filePath("late.moex");bool injected=false,refused=false;const QByteArray sentinel("existing distinct late destination");try{exportOne(race,[&](const QString&phase,U64,U64){if(phase=="Committing new external wrapper"&&!injected){QFile f(race);require(f.open(QIODevice::WriteOnly|QIODevice::NewOnly),"Cannot create race sentinel");require(f.write(sentinel)==sentinel.size(),"Cannot write race sentinel");f.close();injected=true;}return true;});}catch(const std::exception&e){refused=QString::fromUtf8(e.what()).contains("Destination appeared");}
        QFile same(race);require(injected&&refused&&same.open(QIODevice::ReadOnly)&&same.readAll()==sentinel&&QDir(temp.path()).entryList(QDir::Files|QDir::Hidden)==QStringList{"late.moex"},"Late destination was overwritten or stage leaked");
        std::cout<<"New-file stage cancellation and atomic late destination protection passed on the authenticated original source.\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
