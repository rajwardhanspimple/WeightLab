#pragma once
#include <QtCore>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <functional>
namespace wl {
using U64 = quint64;
struct Error : std::runtime_error { explicit Error(const QString &s): std::runtime_error(s.toStdString()) {} };
inline void require(bool yes, const QString &reason) { if (!yes) throw Error(reason); }
struct Tensor {
    QString name, dtype, role, scope, roleEvidence;
    QVector<U64> shape;
    U64 offset=0, bytes=0, elements=0;
    int layer=-1, group=-1, expert=-1, unitBytes=0, blockElements=1, shard=-1;
};
struct LayerSummary {
    U64 bytes=0,elements=0;
    QMap<QString,U64> roleBytes;
    QMap<QString,int> roleCounts;
};
using Progress=std::function<bool(const QString&,U64,U64)>;
enum class SampleVerifyMode { CachedStat, FullRehash };
struct ShardFile {QString name,path,headerHash;U64 bytes=0,headerBytes=0;qint64 modifiedMs=0,metadataChangeMs=std::numeric_limits<qint64>::min();bool verifiedMetadata=false;};
struct Model {
    QVector<ShardFile> shards;
    U64 indexBytes=0;
    QString path, canonicalPath, filename, format, provenance, architecture;
    QVector<Tensor> tensors;
    QMap<int,QVector<int>> layers;
    QMap<int,LayerSummary> layerStats;
    QMap<QString,int> roleCounts;
    U64 fileBytes=0, storageBytes=0, elements=0;
    bool verifiedArchive=false,expertInterchange=false,stale=false,readOnlySourceShard=false,derivedOperator=false,alignedExpert=false,kimiLatentCapsule=false,kimiResidualWrapper=false,kimiMixture=false;
    mutable bool verifiedMetadata=false,verifiedArchiveChunks=false;
    U64 headerBytes=0;
    QString headerHash, conversionParent;
    qint64 modifiedMs=0, metadataChangeMs=std::numeric_limits<qint64>::min();
    QString manifestHash;
    QJsonObject archiveManifest;
    QMap<int,QString> scopedLabels;
    QString groupLabel(int key)const;
    void clearVerificationCache()const{verifiedMetadata=false;verifiedArchiveChunks=false;}
    bool canProbe()const{return verifiedArchive&&!stale&&archiveManifest.value("source").toObject().value("precision").toString()!="NVFP4";}
    bool editableCheckpoint()const{return format=="SafeTensors"&&!expertInterchange&&!stale&&!readOnlySourceShard;}
    void index();
};
struct Sample {
    QVector<double> values; // bounded exact contiguous prefix of decoded scalar weights
    QString description;
    bool rawBytes=false;
    bool rehashed=false;
    int nonFinite=0;
};
struct Binding {
    QJsonObject source;
    QString sha, precision, layout;
    int layer=0, hidden=0, intermediate=0, count=0;
};
struct ExportResult { QString path, manifestHash, fileHash; U64 bytes=0; int chunks=0; };
struct TransferRange {
    QString role, dtype, before, after;
    U64 offset=0, length=0;
};
struct TransferPlan {
    QString verdict, reason, sourceSha, targetSha, manifest, outputSha, output;
    QString sourcePrecision,targetPrecision;
    QJsonObject widthMapping;
    double maxAbsError=0;
    U64 roundedScalars=0;
    QStringList differences;
    QVector<TransferRange> ranges;
    int from=-1, to=-1;
    U64 plannedBytes=0, protectedBytes=0;
    bool allowed=false;
    QJsonObject json()const;
};
// Empty destination is a read-only plan. Staging always rechecks the preview identity.
TransferPlan transferExpert(const QString& archive, const QString& target, const Binding&,
                            int slot, const QString& destination={},const QString& expectedManifest={},
                            const Progress& progress={});
struct ReindexPlan {
    QString sourceSha,review,outputSha,output;QJsonArray edits,audition;bool routerOnly=false;int layer=-1,a=-1,b=-1;U64 planned=0,protectedBytes=0;
    QJsonObject json()const;
};
ReindexPlan reindexSlots(const QString&,const Binding&,int a,int b,const QString&destination={},const QString&expectedPlan={},const Progress&progress={},bool routerOnly=false);
struct RouterRowStagePlan {
    QString sourceSha,review,outputSha,output,tensorName,dtype,beforeRowSha,afterRowSha,activationProvenance;
    int layer=-1,slot=-1,hidden=0;
    U64 targetOffset=0,rowBytes=0,protectedBytes=0;
    double ridgeLambda=0,preTopKOccupancy=-1,postTopKOccupancy=-1,preMeanSoftmaxMass=-1,postMeanSoftmaxMass=-1;
    QJsonObject json()const;
};
RouterRowStagePlan stageCalibratedRouterRow(const QString&,const Binding&,int slot,const QByteArray&calibratedRowBytes,
    const QJsonObject&calibrationReceipt,const QString&destination={},const QString&expectedPlan={},const Progress&progress={});
struct EvidenceContrast {QString treatment,reference,reason;double gain=0,low=0,high=0;bool hasInterval=false;};
struct EvidenceSlice {QString name;int groups=0;U64 tokens=0;QMap<QString,QPair<double,double>> arms;QVector<EvidenceContrast> contrasts;};
struct EvidenceReport {QJsonObject routes;QString routeError,reportFileHash;QString filename,dataset,runtime,provenance,inputHash,method;double confidence=0;bool identity=false,adjusted=false;QVector<EvidenceSlice> slices;};
QJsonObject bridgeExpert(const QString&input,const QString&newOutput,const QString&expectedHeader={},const Progress&progress={});
QJsonObject probeExpert(const QString&archive,const QString&inputs={},const QString&expectedManifest={},const Progress&progress={});
QJsonObject expertOrbit(const QString&checkpoint,const Binding&,const Progress&progress={});
QJsonObject inspectExactWidth(const QString&archive,int requested,const Progress&progress={});
QJsonObject studyWidth(const QString&archive,int retained,const QString&inputs={},const QString&expectedManifest={},const Progress&progress={});
QJsonObject materializeSet(const Model&,const QString&destination,const Progress&progress={});
EvidenceReport readEvidence(const QString&path);
void classifyTensor(Tensor& tensor);
QStringList roleOrder();
Model loadModel(const QString &path,const Progress& progress={});
Sample sample(const Model &m, int tensor, int limit=768,const Progress&progress={},SampleVerifyMode mode=SampleVerifyMode::CachedStat);
Binding readBinding(const QString &path);
bool knownRoutedBase(const Model&);
QVector<int> parseReplayTokens(const QString&);
QJsonObject replayGraniteBlock(const QString&index,const QString&archive,const QVector<int>&tokens,const Progress&progress={});
QJsonObject studyGraniteRouterBias(const QString&index,const QString&archive,const QVector<int>&ids,double offset,bool include=false,const Progress&progress={});
QJsonObject contrastGraniteTokens(const QString&index,const QString&archive,const QVector<int>&tokens,bool includeLogits=false,const Progress&progress={});
QJsonObject scoreGraniteTokens(const QString&index,const QVector<int>&tokens,bool includeLogits=false,const Progress&progress={});
QJsonObject compareRoutedStudy(const QString&index,const QString&archive,const QString&inputs={},const Progress&progress={});
QJsonObject runRouterPolicyCohort(const QString&index,const QString&source,const QString&ledger,const Progress&pg={});
QJsonObject runForeignCohort(const QString&index,const QString&source,const QString&ledger,const Progress&pg={});
QJsonObject studyRouterFactorial(const QString&index,const QString&source,const QVector<int>&ids,double offset,bool full=false,const Progress&pg={});
QJsonObject studyKimiWrapperFactorial(const QString&index,const QString&prefix,const QString&spread,const QString&capsule,const QString&sourceIndex,const QString&config,const QString&header,const QString&adapters,const QVector<int>&ids,double offset,bool full=false,const Progress&pg={});
QJsonObject studyKimiWrapperReceiver(const QString&index,const QString&prefix,const QString&spread,const QString&capsule,const QString&sourceIndex,const QString&config,const QString&header,const QString&adapters,const QVector<int>&ids,bool include=false,const Progress&pg={});
QJsonObject studyForeignTokens(const QString&index,const QString&source,const QVector<int>&ids,bool include=false,const Progress&pg={});
QJsonObject compareCoordinateProjection(const QString&source,const QString&receiver,const QString&vectors={},const QString&expected={},const Progress&pg={});
QJsonObject alignExpertOffline(const QString&sourcePath,const QString&targetPath,const QString&outExpertPath,const QString&outArtifactPath,const QString&modeName,const QString&activationsPath={},double lambda=1e-2,int maxRank=0,const QString&dtypeOverride={},const QString&probesPath={},const Progress&pg={});
QJsonObject alignKimiQwen36Offline(const QString&capsulePath,const QString&indexPath,const QString&configPath,const QString&headerPath,const QString&adaptersPath,const QString&qwenDir,const QString&outExpertPath,const QString&outArtifactPath,const QString&modeName,const QString&activationsPath={},double lambda=1e-2,int maxRank=0,const QString&probesPath={},const Progress&pg={});
QJsonObject exportProjectedExpert(const QString&source,const QString&receiver,int parity,const QString&destination,const QString&expectedSource={},const QString&expectedReceiver={},const Progress&pg={});
QJsonObject verifyProjectedExpert(const QString&derived,const QString&source,const QString&receiver,const Progress&pg={});
QJsonObject probeProjectedExpert(const QString&derived,const QString&inputs={},const Progress&pg={});
QJsonObject olmoeCoverage(const QString&index,const QString&config,const QString&shard,const Progress&pg={});
bool knownOlmoeShardCandidate(const Model&);
QJsonObject exportOlmoeShard(const QString&index,const QString&config,const QString&shard,int layer,int slot,const QString&output,const Progress&progress={});
bool knownGraniteCandidate(const Model&);
Binding knownGraniteBinding(const QString&path,int layer,const Progress&progress={});
QString hashFile(const QString &path,const Progress& progress={});
ExportResult exportExpertMoex(const Model &m, const Binding &b, int slot, const QString &destination,const Progress& progress={});
QString humanBytes(U64 n);
QString humanCount(U64 n);
QString shapeString(const QVector<U64>& shape);
}
