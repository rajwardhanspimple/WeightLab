#pragma once
#include "catalog.hpp"
namespace wl {
inline QString kimiIndexPin(){return "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925";}
struct KimiMetadata { QJsonObject text,header;QString configSHA,headerSHA;U64 headerSize=0; };
Model readKimiReference(const QString&,const Progress&progress={});
KimiMetadata readKimiMetadata(const CatalogData&,const QString&config,const QString&rawJsonHeader);
QJsonObject kimiExpertPreflight(const CatalogData&,const KimiMetadata&,int layer,int expert,const Model* verifiedReference=nullptr);
}
