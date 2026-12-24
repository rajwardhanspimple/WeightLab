#pragma once
#include "catalog.hpp"
namespace wl {
inline QString kimiIndexPin(){return "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925";}
struct KimiMetadata { QJsonObject text,header;QString configSHA,headerSHA;U64 headerSize=0; };
struct KimiStoredMatrix{QString name,packedHash,scaleHash;int rows=0,cols=0;U64 packedStart=0,scaleStart=0;QByteArray packed,scales;};
struct KimiRegion{QVector<KimiStoredMatrix> matrix;QString sourceDigest,indexDigest,headerDigest,configDigest;};
KimiRegion readKimiRegion(const CatalogData&,const KimiMetadata&,const QString&,const Progress&pg={});
QJsonObject probeKimiLatent(const KimiRegion&,const QString&input={},const Progress&pg={});
QJsonObject kimiLatentSyntheticControl();
QJsonObject kimiStorageMap(const KimiStoredMatrix&,const Progress&pg={});
QJsonObject kimiStorageBlock(const KimiRegion&,int matrix,int row,int group);
Model readKimiReference(const QString&,const Progress&progress={});
KimiMetadata readKimiMetadata(const CatalogData&,const QString&config,const QString&rawJsonHeader);
QJsonObject kimiExpertPreflight(const CatalogData&,const KimiMetadata&,int layer,int expert,const Model* verifiedReference=nullptr);
}
