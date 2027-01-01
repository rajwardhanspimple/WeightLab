#pragma once
#include "../../../catalog/catalog.hpp"
namespace wl {
inline constexpr U64 KimiBegin=1268562960,KimiEnd=1286110224;
inline constexpr U64 KimiAdapterBegin=14307344,KimiAdapterEnd=117074960;
inline constexpr auto KimiAdapterSHA="25d10cd5a2c279a8a9f079ca0125fcec2c74560aaa57c8452bc0be575d4a1d71";
inline constexpr auto KimiNormSHA="fa90ca474be73004c05bef2f09c7da7f1ba4cdf5fcb37b568c0efe8d7cae805d";
inline constexpr auto KimiRegionID="627e8079e3ac133a93d922cae5813378a3c8b74dcf984efb3cfc22196453f684";
inline QString kimiIndexPin(){return "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925";}
struct KimiMetadata { QJsonObject text,header;QString configSHA,headerSHA;U64 headerSize=0; };
struct KimiStoredMatrix{QString name,packedHash,scaleHash;int rows=0,cols=0;U64 packedStart=0,scaleStart=0;QByteArray packed,scales;};
struct KimiRegion{QVector<KimiStoredMatrix> matrix;QString sourceDigest,indexDigest,headerDigest,configDigest;};
KimiRegion readKimiRegion(const CatalogData&,const KimiMetadata&,const QString&,const Progress&pg={});
QJsonObject probeKimiLatent(const KimiRegion&,const QString&input={},const Progress&pg={});
QJsonObject kimiLatentSyntheticControl();
QJsonObject exportKimiCapsule(const KimiRegion&,const QString&destination,const Progress&pg={});
QJsonObject verifyKimiCapsule(const QString&,const KimiRegion&,const Progress&pg={});
QJsonObject probeKimiCapsule(const QString&,const QString&inputs={},const QString&expectedManifest={},const Progress&pg={});
void verifyKimiV4SyntheticGuards(const QString&directory);
QJsonObject probeKimiUnitResidual(const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const QString&inputs={},const QString&expectedManifest={},const Progress&pg={});
QJsonObject verifyKimiResidualSyntheticMath();
QJsonObject exportKimiWrapper(const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,int externalWidth,bool spread,const QString&destination,const Progress&pg={});
QJsonObject inspectKimiWrapper(const QString&,const Progress&pg={});
QJsonObject verifyKimiWrapper(const QString&wrapper,const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const Progress&pg={});
QJsonObject probeKimiWrapper(const QString&,const QString&inputs={},const QString&expectedManifest={},const Progress&pg={});
QJsonObject exportKimiMixture(const QString&wrapper,const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const QString&slot1,const QString&dst,const Progress&pg={},const QString&expectedParentManifest={});
QJsonObject inspectKimiMixture(const QString&,const Progress&pg={});
QJsonObject verifyKimiMixture(const QString&path,const QString&wrapper,const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const QString&slot1,const Progress&pg={});
QJsonObject probeKimiMixture(const QString&,double a,double b,const QString&inputs={},const QString&expectedManifest={},const Progress&pg={});
QJsonObject verifyKimiMixtureSyntheticMath();
void verifyKimiMixtureSyntheticGuards(const QString&directory);
QJsonObject qwen36ProbeEnvelope(const QJsonObject&source,const QJsonArray&probes,const QJsonValue&inputHash);
QJsonObject inspectQwen36Source(const QString&,const Progress&pg={});
QJsonObject probeQwen36Source(const QString&directory,const QString&inputs={},const Progress&pg={});
QJsonObject studyKimiQwen36Budget(const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const QString&qwenDirectory,const QString&inputs={},const QString&expectedManifest={},const Progress&pg={},const QString&calibration={},const QString&exportOut={});
QJsonObject captureTargetActivations(const QString&targetPath,int layer,const QString&datasetPath,const QString&destination,const Progress&pg={});
QJsonObject foldKimiLocalSwiGLU(const QString&capsulePath,const QString&indexPath,const QString&configPath,const QString&headerPath,const QString&adapterPath,const QString&targetPath,int layer,int slot,const QString&activationsPath,double maxRelL2Threshold,bool spread,const QString&destination={},const QString&expectedManifest={},const Progress&pg={});
QJsonObject verifyKimiLocalFoldCore(const QString&tmpDir);
void verifyKimiRayDyadicControls();
QJsonObject studyKimiResidualBudget(const QString&capsule,const QString&index,const QString&config,const QString&header,const QString&adapter,const QString&receiver,const QString&inputs={},const QString&expectedManifest={},const QString&expectedReceiver={},const Progress&pg={},const QString&calibration={},const QString&exportOut={});
QJsonObject verifyKimiBudgetSyntheticMath();
void verifyKimiWrapperSyntheticGuards(const QString&directory);
QJsonObject inspectKimiCapsule(const QString&,const Progress&pg={});
QJsonObject kimiStorageMap(const KimiStoredMatrix&,const Progress&pg={});
QJsonObject kimiStorageBlock(const KimiRegion&,int matrix,int row,int group);
Model readKimiReference(const QString&,const Progress&progress={});
KimiMetadata readKimiMetadata(const CatalogData&,const QString&config,const QString&rawJsonHeader,const Progress&progress={});
QJsonObject kimiExpertPreflight(const CatalogData&,const KimiMetadata&,int layer,int expert,const Model* verifiedReference=nullptr);
}
