// Optional local original-source test. No checkpoint writes or original range mutation.
// args: exact V5, V4, index, config, header, original adapters, E1 capture.
#include "engines/kimi/source/kimi-preflight.hpp"
#include <QtCore/QCoreApplication>
#include <QtCore/QDir>
#include <QtCore/QFile>
#include <QtCore/QTemporaryDir>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){
    QCoreApplication app(argc,argv);const auto a=app.arguments();if(a.size()!=8)return 2;
    try{QTemporaryDir temp;require(temp.isValid(),"Cannot create private output test directory");
        auto make=[&](const QString&out,const Progress&pg){return exportKimiMixture(a[1],a[2],a[3],a[4],a[5],a[6],a[7],out,pg);};
        bool sawWrite=false,cancelled=false;const auto out=temp.filePath("cancel.moex");
        try{make(out,[&](const QString&phase,U64 done,U64){if(phase=="Writing new source composition"&&done>64){sawWrite=true;return false;}return true;});}catch(const std::exception&e){cancelled=QString::fromUtf8(e.what()).contains("Cancel",Qt::CaseInsensitive);}
        require(sawWrite&&cancelled&&!QFileInfo::exists(out)&&QDir(temp.path()).entryList(QDir::Files|QDir::Hidden).isEmpty(),"Cancellation left a stage or output");
        const auto race=temp.filePath("late.moex");bool injected=false,refused=false;const QByteArray sentinel("existing late destination; keep every byte");
        try{make(race,[&](const QString&phase,U64,U64){if(phase=="Committing new composition"&&!injected){QFile f(race);require(f.open(QIODevice::WriteOnly|QIODevice::NewOnly),"Cannot create sentinel");require(f.write(sentinel)==sentinel.size(),"Cannot write sentinel");f.close();injected=true;}return true;});}catch(const std::exception&e){refused=QString::fromUtf8(e.what()).contains("Destination appeared");}
        QFile f(race);require(injected&&refused&&f.open(QIODevice::ReadOnly)&&f.readAll()==sentinel&&QDir(temp.path()).entryList(QDir::Files|QDir::Hidden)==QStringList{"late.moex"},"Late destination overwritten or stage leaked");
        const auto mistarget=temp.filePath("changed-parent.moex");bool identity=false;try{(void)exportKimiMixture(a[1],a[2],a[3],a[4],a[5],a[6],a[7],mistarget,{},QString(64,'0'));}catch(const std::exception&e){identity=QString::fromUtf8(e.what()).contains("Opened v5 parent identity changed");}require(identity&&!QFileInfo::exists(mistarget)&&QDir(temp.path()).entryList(QDir::Files|QDir::Hidden)==QStringList{"late.moex"},"Opened parent identity mismatch did not stop export");
        std::cout<<"Actual authenticated source: v6 stage cancellation, late-destination refusal and opened-parent identity guard passed; existing bytes intact.\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
