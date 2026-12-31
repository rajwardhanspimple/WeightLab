// Explicit bounded FP64 teacher-forced score, not a text-generation service.
// Whole-file pins and per-tensor pins are calculated over the SAME stream.
// Each later layer read rechecks its own previously authenticated digest.
namespace {
struct ScoreSource{Model m;QHash<QString,int> id;QVector<QString> pin;QStringList shardHashes;};
ScoreSource pinScoreSource(const QString&index,const Progress&pg){
    const auto cfg=QFileInfo(index).dir().filePath("config.json");QFile fcfg(cfg);require(fcfg.open(QIODevice::ReadOnly)&&fcfg.size()==891&&digest(fcfg.readAll())=="25af0a4e4e85b781fa22c7cab240cda31714254a9d3d0f2f67e079693e1dd614","Exact pinned Granite Base config.json must be next to the index");QFile ix(index);require(ix.open(QIODevice::ReadOnly)&&ix.size()==19171&&digest(ix.readAll())==routedIndexHash,"Expected pinned Granite Base shard index");ScoreSource src;src.m=loadModel(index,pg);require(knownRoutedBase(src.m),"Not the complete pinned Granite Base");src.shardHashes=QStringList{"6933b6375074dc6cc4c0b98c9e126cd5fc899ef0cd80db0a932a232c6393c9cd","271870f88e36f28ca87e86e11fa971b0b3e268fb9ac4495d42c66fdd1bc9d060"};src.pin.resize(src.m.tensors.size());for(int j=0;j<src.m.tensors.size();j++)src.id.insert(src.m.tensors[j].name,j);
    for(int si=0;si<2;si++){const auto&s=src.m.shards[si];QFile f(localShardPath(index,s.name));require(s.name==QString("model-0000%1-of-00002.safetensors").arg(si+1)&&f.open(QIODevice::ReadOnly)&&U64(f.size())==s.bytes,"Granite Base shard unavailable");QVector<int>ordered;for(int j=0;j<src.m.tensors.size();j++)if(src.m.tensors[j].shard==si)ordered<<j;std::sort(ordered.begin(),ordered.end(),[&](int a,int b){return src.m.tensors[a].offset<src.m.tensors[b].offset;});QCryptographicHash full(QCryptographicHash::Sha256);auto header=exact(f,0,s.headerBytes);require(digest(header)==s.headerHash,"Shard header changed");full.addData(header);U64 pos=s.headerBytes;for(int j:ordered){auto&t=src.m.tensors[j];require(t.offset==pos&&t.bytes>0&&t.dtype=="BF16","Unexpected storage interval in pinned model");QCryptographicHash h(QCryptographicHash::Sha256);U64 remain=t.bytes;while(remain){report(pg,QString("Verifying original Base shard %1 / 2").arg(si+1),pos,s.bytes);auto z=f.read(qint64(qMin<U64>(remain,4*MiB)));require(!z.isEmpty(),"Truncated original shard");h.addData(z);full.addData(z);pos+=U64(z.size());remain-=U64(z.size());}src.pin[j]=QString::fromLatin1(h.result().toHex());}require(pos==s.bytes&&U64(f.size())==s.bytes&&QString::fromLatin1(full.result().toHex())==src.shardHashes[si],"Whole shard failed its original pinned digest");}
    return src;
}
QByteArray scoreTensor(const ScoreSource&s,const QString&name,const QVector<U64>&shape,const Progress&pg={}){
    require(s.id.contains(name),"Missing full-score tensor: "+name);int j=s.id.value(name);const auto&t=s.m.tensors[j];require(t.shape==shape&&t.dtype=="BF16"&&t.bytes<=128*MiB,"Unexpected score tensor dimensions: "+name);const auto&sh=s.m.shards[t.shard];QFile f(sh.path);require(f.open(QIODevice::ReadOnly)&&U64(f.size())==sh.bytes&&f.seek(qint64(t.offset)),"Original file unavailable at verified interval");QByteArray a;a.reserve(int(t.bytes));QCryptographicHash h(QCryptographicHash::Sha256);while(U64(a.size())<t.bytes){report(pg,"Checking "+name,U64(a.size()),t.bytes);auto z=f.read(qint64(qMin<U64>(t.bytes-U64(a.size()),4*MiB)));require(!z.isEmpty(),"Original tensor truncated");a+=z;h.addData(z);}require(QString::fromLatin1(h.result().toHex())==s.pin[j],"Original tensor changed after full-file verification");return a;
}
struct FullRoutes{QVector<QVector<int>> ids;QVector<QVector<double>> weights;};
FullRoutes fullRoutes(const QVector<float>&gate,const QVector<QVector<double>>&x,int e,int k,double offset=0,QJsonArray* evidence=nullptr){
    require(!x.isEmpty()&&k>=1&&k<=e&&gate.size()==x[0].size()*e,"Unexpected router shape");FullRoutes out;
    for(int t=0;t<x.size();t++){const auto&v=x[t];QVector<double>scores(e);for(int i=0;i<e;i++){double z=0;for(int j=0;j<v.size();j++)z+=gate[i*v.size()+j]*v[j];scores[i]=z;}
        FixedRank ranked;if(evidence){require(e==32&&k==8,"Fixed router study requires pinned top-8/32");auto row=fixedBiasEvidence(scores,offset,ranked);row["position"]=t;evidence->append(row);}else{require(offset==0,"Biased routes require an explicit evidence record");ranked=rankFixedRouter(scores,k);}out.ids<<ranked.ids;out.weights<<ranked.weights;
    }return out;
}
QVector<double> runFullExpert(const QVector<float>&fused,const QVector<float>&down,const QVector<double>&x,int F){
    int H=x.size();QVector<double>z(F),y(H);for(int i=0;i<F;i++){auto*g=fused.constData()+i*H,*u=fused.constData()+(F+i)*H;double a=0,b=0;for(int j=0;j<H;j++){a+=g[j]*x[j];b+=u[j]*x[j];}const double e=std::exp(-std::abs(a));z[i]=(a>=0?a/(1+e):a*e/(1+e))*b;}for(int j=0;j<H;j++){const auto*dr=down.constData()+j*F;double a=0;for(int i=0;i<F;i++)a+=dr[i]*z[i];y[j]=a;}return y;
}

}
namespace {
#include "batched-forward.inc"

}
QJsonObject scoreGraniteTokens(const QString&index,const QVector<int>&ids,bool include,const Progress&pg){
    require(ids.size()>=2&&ids.size()<=5,"Score one through four next-token targets: give two through five IDs");for(int id:ids)require(id>=0&&id<49152,"ID outside pinned vocabulary");return forwardArms(pinScoreSource(index,pg),ids,include,pg,{TokenArm::Original}).first();
}
#include "token-contrast-core.inc"
#include "foreign-token-core.inc"
#include "foreign-cohort-core.inc"
#include "../routing/router-factorial-core.inc"
#include "../routing/policy-cohort-core.inc"
#include "../routing/router-bias-core.inc"
