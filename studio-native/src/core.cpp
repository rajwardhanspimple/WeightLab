#include "engines/models/olmoe-shard-ids.hpp"
#include <cfenv>
#include "engines/routing/router-bias.hpp"
#include "engines/kimi/source/kimi-preflight.hpp"
#include "engines/scoring/batch-plan.hpp"
#include "engines/scoring/cohort-statistics.hpp"
#include "core.hpp"
#include "inspection/binary-page.hpp"
#include "inspection/io-metrics.hpp"
#include "engines/routing/policy-cohort-stats.hpp"
#include "catalog/catalog.hpp"
#include "engines/routing/routed-solver.hpp"
#include "engines/scoring/causal-prefix.hpp"
#include "engines/scoring/score-math.hpp"
#include "inspection/quant-lens.hpp"
#include <QtEndian>
#include <algorithm>
#include <limits>
#include <cstring>
#ifdef Q_OS_WIN
#include <windows.h>
#else
#include <unistd.h>
#endif
namespace wl {
namespace {
constexpr U64 MiB=1024*1024, MaxHeader=64*MiB, MaxTensorCount=500000, MaxExactJson=9007199254740991ULL;
thread_local IoMetrics* gIoMetrics=nullptr;
inline void noteRead(const QFile&f,U64 n){if(!gIoMetrics||!n)return;gIoMetrics->readBytes+=n;gIoMetrics->readByFile[QFileInfo(f.fileName()).absoluteFilePath()]+=n;}
inline void noteWrite(U64 n){if(gIoMetrics&&n)gIoMetrics->writeBytes+=n;}
inline void noteSha(U64 n){if(gIoMetrics&&n)gIoMetrics->sha256Bytes+=n;}
QString readError(const QString &path){return QStringLiteral("Cannot open ") + path;}
U64 add(U64 a,U64 b,const QString&context){require(a<=std::numeric_limits<U64>::max()-b,"Overflow: "+context);return a+b;}
U64 multiply(U64 a,U64 b,const QString&context){require(!b || a<=std::numeric_limits<U64>::max()/b,"Overflow: "+context);return a*b;}
U64 integer(const QJsonValue& v,U64 min,U64 max,const QString&field){
    require(v.isDouble(), "Expected integer: "+field);double d=v.toDouble();
    require(std::isfinite(d)&&d>=double(min)&&d<=double(qMin(max,MaxExactJson))&&std::floor(d)==d,"Out-of-range integer: "+field);
    return U64(d);
}
U64 product(const QVector<U64>&s){U64 n=1; for(U64 x:s)n=multiply(n,x,"tensor shape");return n;}
QByteArray exact(QFile &f,U64 start,U64 n){
    require(start<=U64(f.size())&&n<=U64(f.size())-start&&n<=U64(std::numeric_limits<int>::max()),"Read range outside file");
    require(f.seek(qint64(start)),"Seek failed");auto out=f.read(qint64(n));
    require(U64(out.size())==n,"Truncated file");noteRead(f,n);return out;
}
QString digest(const QByteArray&b){noteSha(U64(b.size()));return QString::fromLatin1(QCryptographicHash::hash(b,QCryptographicHash::Sha256).toHex());}
QByteArray rawHash(const QByteArray&b){noteSha(U64(b.size()));return QCryptographicHash::hash(b,QCryptographicHash::Sha256);}
QString hexHash(const QJsonValue&v){QString s=v.toString();require(QRegularExpression("^[0-9a-f]{64}$").match(s).hasMatch(),"Invalid SHA-256");return s;}
QByteArray serialize(const QJsonValue& v){
    QByteArray b=QJsonDocument(QJsonArray{v}).toJson(QJsonDocument::Compact);
    return b.mid(1,b.size()-2);
}
QByteArray ordered(const QVector<QPair<QString,QByteArray>>&pairs){
    QByteArray b="{";
    for(int i=0;i<pairs.size();++i){if(i)b+=','; b+=serialize(pairs[i].first)+":"+pairs[i].second;}return b+'}';
}
// Qt's JSON parser validates syntax; this preliminary bounded walk refuses duplicate object keys
// (including keys spelled with equivalent Unicode escapes) instead of silently overwriting them.
class DuplicateScan {
    const QByteArray &b; int i=0; int nodes=0;
    void ws(){while(i<b.size()&&(b[i]==' '||b[i]=='\n'||b[i]=='\r'||b[i]=='\t'))i++;}
    char peek(){ws();return i<b.size()?b[i]:0;}
    void expect(char c){ws();require(i<b.size()&&b[i++]==c,"Malformed JSON");}
    QByteArray str(){ws();require(i<b.size()&&b[i]=='"',"Invalid JSON string");int s=i++;
        while(i<b.size()){
            char c=b[i++];if(c=='\\'){require(i<b.size(),"Truncated escape");i++;}else if(c=='"')return b.mid(s,i-s);
        } throw Error("Unterminated JSON string");
    }
    void value(int depth){require(depth<=64&&++nodes<=4000000,"JSON nesting or object budget exceeded");char c=peek();
      if(c=='{'){expect('{');QSet<QString> keys;if(peek()=='}'){i++;return;}while(true){
          QByteArray key=str();QJsonParseError e;auto d=QJsonDocument::fromJson("["+key+"]",&e);require(e.error==QJsonParseError::NoError&&d.isArray(),"Bad key");
          QString k=d.array().at(0).toString();require(!keys.contains(k),"Duplicate JSON key: "+k);keys.insert(k);expect(':');value(depth+1);
          c=peek();if(c=='}'){i++;return;}expect(',');
      }}else if(c=='['){expect('[');if(peek()==']'){i++;return;}while(true){value(depth+1);c=peek();if(c==']'){i++;return;}expect(',');}}
      else if(c=='"')str();else{int s=i;while(i<b.size()&&!QByteArray(",]} \r\n\t").contains(b[i]))i++;require(i>s,"Malformed JSON value");}
    }
public: explicit DuplicateScan(const QByteArray&s):b(s){} void run(){value(0);ws();require(i==b.size(),"Trailing JSON data");}
};
QJsonObject object(const QByteArray&b){require(!b.isEmpty()&&U64(b.size())<=MaxHeader,"JSON size invalid");DuplicateScan(b).run();QJsonParseError e;auto d=QJsonDocument::fromJson(b,&e);require(e.error==QJsonParseError::NoError&&d.isObject(),"Invalid JSON object: "+e.errorString());return d.object();}
void fields(const QJsonObject&o,const QStringList&names){require(o.size()==names.size(),"Unexpected or missing fields");for(const auto&k:names)require(o.contains(k),"Missing field: "+k);}
QVector<U64> shape(const QJsonValue&v){require(v.isArray()&&v.toArray().size()<=8,"Unsupported tensor rank");QVector<U64>s;for(const auto&n:v.toArray())s<<integer(n,0,MaxExactJson,"dimension");return s;}
QJsonArray shapeJson(const QVector<U64>&s){QJsonArray out;for(U64 n:s)out.append(double(n));return out;}
struct Type{QString name;int unit;int block;};
Type safeType(const QString&s){
    static const QMap<QString,int> types{{"BOOL",1},{"I8",1},{"U8",1},{"F8_E4M3",1},{"F8_E5M2",1},{"F8_E4M3FN",1},{"I16",2},{"U16",2},{"F16",2},{"BF16",2},{"I32",4},{"U32",4},{"F32",4},{"I64",8},{"U64",8},{"F64",8}};
    require(types.contains(s),"Unsupported SafeTensors dtype: "+s);return {s,types[s],1};
}
Type ggmlType(quint32 i){
    static const QMap<quint32,Type> t{{0,{"F32",4,1}},{1,{"F16",2,1}},{2,{"Q4_0",18,32}},{3,{"Q4_1",20,32}},{6,{"Q5_0",22,32}},{7,{"Q5_1",24,32}},{8,{"Q8_0",34,32}},{9,{"Q8_1",36,32}},{10,{"Q2_K",84,256}},{11,{"Q3_K",110,256}},{12,{"Q4_K",144,256}},{13,{"Q5_K",176,256}},{14,{"Q6_K",210,256}},{15,{"Q8_K",292,256}},{16,{"IQ2_XXS",66,256}},{17,{"IQ2_XS",74,256}},{18,{"IQ3_XXS",98,256}},{19,{"IQ1_S",50,256}},{20,{"IQ4_NL",18,32}},{21,{"IQ3_S",110,256}},{22,{"IQ2_S",82,256}},{23,{"IQ4_XS",136,256}},{24,{"I8",1,1}},{25,{"I16",2,1}},{26,{"I32",4,1}},{27,{"I64",8,1}},{28,{"F64",8,1}},{29,{"IQ1_M",56,256}},{30,{"BF16",2,1}},{34,{"TQ1_0",54,256}},{35,{"TQ2_0",66,256}},{39,{"MXFP4",17,32}},{40,{"NVFP4",36,64}},{41,{"Q1_0",18,128}},{42,{"Q2_0",18,64}},{43,{"F8_E4M3",1,1}}};
    require(t.contains(i),"Unknown or removed GGML tensor type: "+QString::number(i));return t[i];
}
void validateRanges(QVector<Tensor>&ts,U64 dataStart,U64 fileSize,bool contiguous){
    QVector<int>idx;idx.reserve(ts.size());for(int i=0;i<ts.size();i++)idx<<i;
    std::sort(idx.begin(),idx.end(),[&](int i,int j){auto&a=ts[i];auto&b=ts[j];return a.offset!=b.offset?a.offset<b.offset:a.bytes<b.bytes;});
    U64 cursor=dataStart;
    for(int i:idx){auto&t=ts[i];require(t.offset>=dataStart&&t.offset<=fileSize&&t.bytes<=fileSize-t.offset,"Tensor range outside file: "+t.name);
      require(t.offset>=cursor,"Overlapping tensor ranges: "+t.name);
      if(contiguous)require(t.offset==cursor,"Gap in tensor ranges: "+t.name);
      cursor=t.offset+t.bytes;
    }
    if(contiguous)require(cursor==fileSize,"Unindexed trailing data");
}
void report(const Progress&p,const QString&stage,U64 done,U64 total){if(p)require(p(stage,done,total),"Cancelled");}
Model safeModel(QFile&f,Model m,const Progress&progress){
    QByteArray b=exact(f,0,8);U64 n=qFromLittleEndian<quint64>(reinterpret_cast<const uchar*>(b.constData()));require(n>=2&&n<=MaxHeader&&n<=m.fileBytes-8,"Invalid SafeTensors header size");
    report(progress,"Reading SafeTensors header",0,n);auto o=object(exact(f,8,n));report(progress,"Validating tensor descriptors",0,o.size());require(U64(o.size())<=MaxTensorCount,"Tensor count exceeds budget");
    U64 base=n+8;m.headerBytes=base;m.format="SafeTensors";m.architecture="Header-derived topology";
    int seen=0;for(auto it=o.begin();it!=o.end();++it){
      if((seen++&511)==0)report(progress,"Validating tensor descriptors",seen,o.size());
      if(it.key()=="__metadata__"){require(it.value().isObject(),"Metadata must be object");auto meta=it.value().toObject();for(auto v:meta)require(v.isString(),"Non-string SafeTensors metadata");
        m.expertInterchange=meta.value("weightlab.interchange").toString()=="weightlab.expert-safetensors/1";
        if(meta.contains("weightlab_parent_sha256"))m.conversionParent=meta["weightlab_parent_sha256"].toString();
        continue;}
      require(it.value().isObject(),"Bad tensor descriptor");auto d=it.value().toObject();fields(d,{"dtype","shape","data_offsets"});
      Tensor t;t.name=it.key();t.dtype=d["dtype"].toString();auto tt=safeType(t.dtype);
      t.unitBytes=tt.unit;t.shape=shape(d["shape"]);t.elements=product(t.shape);
      auto offsets=d["data_offsets"].toArray();require(offsets.size()==2,"Expected offset pair");U64 start=integer(offsets[0],0,m.fileBytes-base,"data offset"),end=integer(offsets[1],0,m.fileBytes-base,"data end");
      t.bytes=multiply(t.elements,tt.unit,t.name);require(end>=start&&end-start==t.bytes,"Byte size disagrees with dtype/shape: "+t.name);t.offset=base+start;
      classifyTensor(t);m.tensors<<t;
    }
    if(m.expertInterchange)m.architecture="Standalone expert tensors · not a checkpoint";
    require(!m.tensors.isEmpty(),"Checkpoint contains no tensors");validateRanges(m.tensors,base,m.fileBytes,true);return m;
}
class GReader{
    QFile &f;
    void budget(U64 n){require(U64(f.pos())<=MaxHeader&&n<=MaxHeader-U64(f.pos()),"GGUF header exceeds 64 MiB budget");}
public:
    explicit GReader(QFile&file):f(file){}
    QByteArray take(U64 n){budget(n);require(n<=U64(f.size()-f.pos())&&n<=U64(INT_MAX),"Truncated GGUF header");auto b=f.read(qint64(n));require(U64(b.size())==n,"Short GGUF read");return b;}
    U64 u64(){auto b=take(8);return qFromLittleEndian<quint64>(reinterpret_cast<const uchar*>(b.constData()));}
    quint32 u32(){auto b=take(4);return qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(b.constData()));}
    QString str(){U64 n=u64();require(n<=16*MiB,"GGUF string exceeds limit");auto b=take(n);auto s=QString::fromUtf8(b);require(s.toUtf8()==b,"Invalid GGUF UTF-8");return s;}
    void skip(U64 n){budget(n);require(n<=U64(f.size()-f.pos())&&f.seek(f.pos()+qint64(n)),"Truncated GGUF metadata");}
    QVariant value(quint32 type,bool capture=false,int depth=0){
      require(depth<2,"Nested GGUF arrays unsupported");static const QMap<quint32,int>w{{0,1},{1,1},{2,2},{3,2},{4,4},{5,4},{6,4},{7,1},{10,8},{11,8},{12,8}};
      if(type==8){if(capture)return str();U64 n=u64();skip(n);return {};}
      if(type==9){quint32 e=u32();U64 n=u64();require(n<=10000000&&e!=9,"Unsupported GGUF metadata array");if(w.contains(e))skip(multiply(n,w[e],"array length"));else if(e==8)for(U64 i=0;i<n;i++)value(e,false,depth+1);else throw Error("Unknown GGUF array element type");return {};}
      require(w.contains(type),"Unknown GGUF metadata type");
      if(capture&&type==4)return u32();
      skip(w[type]);return {};
    }
};
Model ggufModel(QFile&f,Model m,const Progress&progress){
    require(f.seek(4),"GGUF seek");GReader r(f);auto version=r.u32();require(version==2||version==3,"Only little-endian GGUF v2/v3 supported");
    U64 nt=r.u64(),nk=r.u64();require(nt>0&&nt<=MaxTensorCount&&nk<=MaxTensorCount,"Invalid GGUF counts");U64 align=32;m.format="GGUF v"+QString::number(version);
    QSet<QString>keys;for(U64 n=0;n<nk;++n){if((n&511)==0)report(progress,"Reading GGUF metadata",n,nk);QString k=r.str();require(!keys.contains(k),"Duplicate metadata key: "+k);keys.insert(k);quint32 type=r.u32();
      if(k=="general.alignment"){require(type==4,"Bad GGUF alignment type");align=r.value(type,true).toUInt();require(align>0&&align<=MiB&&(align&(align-1))==0,"Bad GGUF alignment");}
      else if(k=="general.architecture"){require(type==8,"Bad architecture metadata");m.architecture=r.value(type,true).toString();}
      else r.value(type);
    }
    keys.clear();for(U64 i=0;i<nt;i++){if((i&511)==0)report(progress,"Reading GGUF tensor directory",i,nt);Tensor t;t.name=r.str();require(!keys.contains(t.name),"Duplicate GGUF tensor");keys.insert(t.name);quint32 rank=r.u32();require(rank>=1&&rank<=4,"Bad GGUF tensor rank");for(quint32 d=0;d<rank;d++){U64 v=r.u64();require(v>0,"Empty GGUF dimension");t.shape.prepend(v);}
      auto ty=ggmlType(r.u32());t.dtype=ty.name;t.unitBytes=ty.unit;t.blockElements=ty.block;t.elements=product(t.shape);require(t.shape.last()%ty.block==0,"GGUF row violates quant block geometry");t.bytes=multiply(t.elements/ty.block,ty.unit,t.name);t.offset=r.u64();
      require(t.offset%align==0,"Unaligned GGUF tensor");classifyTensor(t);m.tensors<<t;
    }
    U64 base=add(U64(f.pos()),align-1,"GGUF alignment")&~(align-1);require(base<=m.fileBytes&&base<=MaxHeader+MiB,"GGUF data start exceeds file or header budget");m.headerBytes=base;for(auto&t:m.tensors)t.offset=add(base,t.offset,t.name);
    validateRanges(m.tensors,base,m.fileBytes,false);return m;
}
struct Spec{QString role,dtype;QVector<U64>shape;U64 size=0,offset=0;QString hash;QString storedName={};int shard=-1;QString shardName={};};
constexpr auto TranslatedProfile="translated-swiglu-v1";
bool isFp4Precision(const QString&p){return p=="NVFP4"||p=="FP4";}
bool isQuantPrecision(const QString&p){return isFp4Precision(p)||p=="MXFP4";}
QByteArray contract(const Binding&b){
    const QString quant=isFp4Precision(b.precision)?"e2m1-low-first+e4m3-block16+f32-weight-and-input-scales":b.precision=="MXFP4"?"e2m1-low-first+e8m0-block32":"none";
    return ordered({{"graph",serialize("bias-free-silu(gate)*up->down")},{"axes",serialize("out,in")},{"storage",serialize("row-major-le")},{"router",serialize(b.source["profile"]==ArchiveOnlyProfile?"source-description-only":"keep-target")},{"shared",serialize(b.source["profile"]==ArchiveOnlyProfile?"not-included":"keep-target")},{"quantization",serialize(quant)}});
}
Binding parseBinding(const QJsonObject&o){
    QStringList names{"schema","profile","checkpoint","revision","sha256","basisSha256","layer","expertIds","topK","hidden","intermediate","precision","layout","router"};fields(o,names);
    const QString prof=o["profile"].toString();
    require(o["schema"].toString()=="weightlab.binding/2"&&(prof=="swiglu-v1"||prof==ArchiveOnlyProfile||prof==TranslatedProfile),"Unsupported bound SwiGLU profile");
    for(const auto&k:QStringList{"profile","checkpoint","revision","precision","layout","router"})require(QRegularExpression("^[a-zA-Z0-9_./:+@-]{1,180}$").match(o[k].toString()).hasMatch(),"Invalid binding field "+k);
    Binding b;b.source=o;b.sha=hexHash(o["sha256"]);hexHash(o["basisSha256"]);
    b.layer=int(integer(o["layer"],0,8191,"layer"));b.hidden=int(integer(o["hidden"],1,131072,"hidden"));b.intermediate=int(integer(o["intermediate"],1,131072,"intermediate"));
    auto e=o["expertIds"].toArray();b.count=e.size();require(b.count>=1&&b.count<=1024,"Invalid expert count");integer(o["topK"],1,b.count,"topK");for(int i=0;i<b.count;i++)require(integer(e[i],0,b.count-1,"expert id")==U64(i),"Noncanonical expert order");
    b.precision=o["precision"].toString();b.layout=o["layout"].toString();require(QStringList{"F32","BF16","F16","NVFP4","FP4","MXFP4"}.contains(b.precision),"Unsupported portable precision");
    const bool routerOk=prof==ArchiveOnlyProfile?(o["router"]=="softmax-topk-no-renorm"&&!isQuantPrecision(b.precision)):(o["router"]=="softmax-topk-renorm"||o["router"]=="softmax-topk-no-renorm");
    require(QStringList{"split","stacked","fused"}.contains(b.layout)&&routerOk,"Unsupported graph/router layout");return b;
}
QByteArray bindingBytes(const Binding &b){
    QVector<QPair<QString,QByteArray>> p;for(const auto&n:QStringList{"schema","profile","checkpoint","revision","sha256","basisSha256","layer","expertIds","topK","hidden","intermediate","precision","layout","router"})p.append({n,serialize(b.source[n])});return ordered(p);
}
QVector<Spec> specs(const Binding&b){
    QVector<Spec>out;auto put=[&](QString name,QString type,QVector<U64> dims){auto size=multiply(product(dims),safeType(type).unit,"portable projection");require(size&&size<=MaxExactJson,"Portable chunk size exceeds limit");out<<Spec{name,type,dims,size,0,{}};};
    for(auto p:QStringList{"gate","up","down"}){
      U64 rows=p=="down"?b.hidden:b.intermediate, cols=p=="down"?b.intermediate:b.hidden;
      if(isFp4Precision(b.precision)){require(cols%16==0,"FP4/NVFP4 group alignment");put(p+".weight","U8",{rows,cols/2});put(p+".weight_scale","F8_E4M3",{rows,cols/16});put(p+".weight_scale_2","F32",{1});put(p+".input_scale","F32",{1});}
      else if(b.precision=="MXFP4"){require(cols%32==0,"MXFP4 group alignment");put(p+".weight","U8",{rows,cols/2});put(p+".weight_scale","U8",{rows,cols/32});}
      else put(p+".weight",b.precision,{rows,cols});
    }return out;
}
#include "engines/models/granite-slot.inc"
QVector<Spec> boundSlot(const Model&m,const Binding&b,int slot,QVector<QVector<Spec>>*all=nullptr){
    require(slot>=0&&slot<b.count,"Target expert slot out of range");
    require(!m.expertInterchange,"Standalone expert interchange is not a target checkpoint");
    QMap<QString,Tensor>map;for(auto&t:m.tensors)map[t.name]=t;
    const QString prefix=QString("model.layers.%1.block_sparse_moe.").arg(b.layer);
    // Presence of the alternate operator must never silently fall back to an
    // unrelated .mlp subtree in the same layer.
    auto first=map.lowerBound(prefix);if(first!=map.end()&&first.key().startsWith(prefix))return graniteSlot(m,b,slot,map,all);
    QString base="model.layers."+QString::number(b.layer)+".mlp.";QString routerName=base+"gate.weight";require(map.contains(routerName),"Missing exact router");auto router=map[routerName];
    require(router.shape==QVector<U64>{U64(b.count),U64(b.hidden)}&&QStringList{"F32","F16","BF16"}.contains(router.dtype),"Router axes/precision disagree with binding");
    auto es=specs(b);QSet<QString> used{routerName};
    auto shardBound=[&](const Tensor&t)->U64{return t.shard>=0?m.shards[t.shard].bytes:m.fileBytes;};
    auto shardLabel=[&](const Tensor&t)->QString{return t.shard>=0?m.shards[t.shard].name:QString();};
    auto findFirst=[&](const QStringList&candidates)->QString{for(const auto&c:candidates)if(map.contains(c))return c;return {};};
    const QString fusedGateUp=findFirst({base+"experts.gate_up_proj.weight",base+"experts.gate_up_proj"});
    const QString fusedDown=findFirst({base+"experts.down_proj.weight",base+"experts.down_proj"});
    const bool isFused=(b.layout=="fused")||((b.layout=="stacked")&&!fusedGateUp.isEmpty()&&!fusedDown.isEmpty());
    if(isFused){
        require(!fusedGateUp.isEmpty()&&!fusedDown.isEmpty(),"Missing packed 3D fused gate_up_proj or down_proj tensor");
        const QString guBase=fusedGateUp.endsWith(".weight")?fusedGateUp.left(fusedGateUp.size()-7):fusedGateUp;
        const QString dnBase=fusedDown.endsWith(".weight")?fusedDown.left(fusedDown.size()-7):fusedDown;
        used.insert(fusedGateUp);used.insert(fusedDown);
        const bool isFp4=isFp4Precision(b.precision),isMx=b.precision=="MXFP4";
        QString guScale,dnScale,guScale2,dnScale2,guInput,dnInput;
        if(isFp4||isMx){
            guScale=findFirst({guBase+".weight_scale",guBase+"_scale"});
            dnScale=findFirst({dnBase+".weight_scale",dnBase+"_scale"});
            require(!guScale.isEmpty()&&!dnScale.isEmpty(),"Missing fused quantized weight_scale sidecar");
            used.insert(guScale);used.insert(dnScale);
        }
        if(isFp4){
            guScale2=findFirst({guBase+".weight_scale_2",guBase+"_scale_2"});
            dnScale2=findFirst({dnBase+".weight_scale_2",dnBase+"_scale_2"});
            guInput=findFirst({guBase+".input_scale",guBase+"_input_scale"});
            dnInput=findFirst({dnBase+".input_scale",dnBase+"_input_scale"});
            require(!guScale2.isEmpty()&&!dnScale2.isEmpty()&&!guInput.isEmpty()&&!dnInput.isEmpty(),"Missing fused FP4 scale_2 or input_scale sidecar");
            used.insert(guScale2);used.insert(dnScale2);used.insert(guInput);used.insert(dnInput);
        }
        const U64 e=b.count;
        auto resolveFused=[&](int k){
            auto parts=es;
            for(auto&s:parts){
                const bool isDown=s.role.startsWith("down.");
                const bool isUp=s.role.startsWith("up.");
                const QString suffix=s.role.mid(s.role.indexOf('.')+1);
                const Tensor*t=nullptr;
                if(suffix=="weight"){
                    t=&map.constFind(isDown?fusedDown:fusedGateUp).value();
                    const QVector<U64> expected=isDown?QVector<U64>{e,s.shape[0],s.shape[1]}:QVector<U64>{e,2*s.shape[0],s.shape[1]};
                    require(t->dtype==s.dtype&&t->shape==expected&&t->bytes==multiply(isDown?e:2*e,s.size,"fused expert bytes"),"Fused weight tensor mismatch: "+t->name);
                    s.offset=t->offset+(isDown?U64(k)*s.size:U64(k)*2*s.size+(isUp?s.size:0));
                }else if(suffix=="weight_scale"){
                    t=&map.constFind(isDown?dnScale:guScale).value();
                    const QVector<U64> expected=isDown?QVector<U64>{e,s.shape[0],s.shape[1]}:QVector<U64>{e,2*s.shape[0],s.shape[1]};
                    require(t->dtype==s.dtype&&t->shape==expected&&t->bytes==multiply(isDown?e:2*e,s.size,"fused scale bytes"),"Fused weight_scale mismatch: "+t->name);
                    s.offset=t->offset+(isDown?U64(k)*s.size:U64(k)*2*s.size+(isUp?s.size:0));
                }else if(suffix=="weight_scale_2"||suffix=="input_scale"){
                    const QString&tName=suffix=="weight_scale_2"?(isDown?dnScale2:guScale2):(isDown?dnInput:guInput);
                    t=&map.constFind(tName).value();
                    require(t->dtype==s.dtype,"Fused scalar scale dtype mismatch: "+t->name);
                    if(isDown){
                        require((t->shape==QVector<U64>{e}||t->shape==QVector<U64>{e,1})&&t->bytes==multiply(e,s.size,"fused down scalar scale"),"Fused down scalar scale mismatch: "+t->name);
                        s.offset=t->offset+U64(k)*s.size;
                    }else{
                        require((t->shape==QVector<U64>{e,2}||t->shape==QVector<U64>{e,2,1})&&t->bytes==multiply(2*e,s.size,"fused gate_up scalar scale"),"Fused gate_up scalar scale mismatch: "+t->name);
                        s.offset=t->offset+U64(k)*2*s.size+(isUp?s.size:0);
                    }
                }else throw Error("Unexpected fused role: "+s.role);
                s.storedName=t->name;s.shard=t->shard;s.shardName=shardLabel(*t);
                const U64 bound=shardBound(*t);
                require(s.offset<=bound&&s.size<=bound-s.offset,"Fused projection outside shard bounds: "+t->name);
            }
            return parts;
        };
        for(auto it=map.begin();it!=map.end();++it){
            if(it.key().startsWith(base)&&!used.contains(it.key())){
                const bool sharedOk=it.key().startsWith(base+"shared_expert");
                require(sharedOk,"Unrecognized target MLP operator/sidecar: "+it.key());
            }
        }
        if(all){all->reserve(b.count);for(int k=0;k<b.count;++k)all->append(resolveFused(k));return all->at(slot);}
        return resolveFused(slot);
    }
    bool stacked=b.layout=="stacked";if(all)all->fill(es,b.count);
    for(int k=0;k<b.count;k++)for(int j=0;j<es.size();j++){
      auto s=es[j];QString role=s.role;role.replace(role.indexOf('.'),1,"_proj.");QString name=base+"experts."+(stacked?QString():QString::number(k)+".")+role;require(map.contains(name),"Missing bound tensor: "+name);
      auto t=map[name];auto expected=s.shape;if(stacked)expected.prepend(U64(b.count));require(t.dtype==s.dtype&&t.shape==expected&&t.bytes==multiply(s.size,stacked?b.count:1,"expert bytes"),"Bound tensor mismatch: "+name);used.insert(name);
      if(k==slot||all){
          s.offset=t.offset+(stacked?U64(k)*s.size:0);s.storedName=t.name;s.shard=t.shard;s.shardName=shardLabel(t);
          const U64 bound=shardBound(t);require(s.offset<=bound&&s.size<=bound-s.offset,"Bound projection outside shard bounds: "+name);
          if(k==slot)es[j]=s;if(all)(*all)[k][j]=s;
      }
    }
    for(auto it=map.begin();it!=map.end();++it){
        if(it.key().startsWith(base)&&!used.contains(it.key())){
            const bool sharedOk=it.key().startsWith(base+"shared_expert");
            require(sharedOk,"Unrecognized target MLP operator/sidecar: "+it.key());
        }
    }
    return es;
}
double half(quint16 h){int s=h>>15,e=(h>>10)&31,f=h&1023;double v=e==0?std::ldexp(double(f),-24):e==31?(f?NAN:INFINITY):std::ldexp(1.+f/1024.,e-15);return s?-v:v;}
double decode(const uchar*p,const QString&t){
    if(t=="F32"){quint32 u=qFromLittleEndian<quint32>(p);float x;std::memcpy(&x,&u,4);return x;}
    if(t=="F64"){quint64 u=qFromLittleEndian<quint64>(p);double x;std::memcpy(&x,&u,8);return x;}
    if(t=="F16")return half(qFromLittleEndian<quint16>(p));
    if(t=="BF16"){quint32 u=quint32(qFromLittleEndian<quint16>(p))<<16;float f;std::memcpy(&f,&u,4);return f;}
    if(t=="I8")return qint8(*p);
    if(t=="U8"||t=="BOOL")return *p;
    if(t=="I16")return qFromLittleEndian<qint16>(p);
    if(t=="U16")return qFromLittleEndian<quint16>(p);
    if(t=="I32")return qFromLittleEndian<qint32>(p);
    if(t=="U32")return qFromLittleEndian<quint32>(p);
    // 64-bit ints may be unrepresentable as double: preview their bytes instead.
    return NAN;
}
bool nativeScalar(const QString&t){return QStringList{"F32","F64","F16","BF16","I8","U8","BOOL","I16","U16","I32","U32"}.contains(t);}
void streamSegment(QFile&f,U64 start,U64 length,const Spec*spec=nullptr,QIODevice*out=nullptr,const Progress&progress={},const QString&phase="Hashing local data",QCryptographicHash*h1=nullptr,QCryptographicHash*h2=nullptr,QByteArray*prefix=nullptr,U64 prefixBytes=0){
    require(start<=U64(f.size())&&length<=U64(f.size())-start&&f.seek(qint64(start)),"Invalid segment range");
    constexpr U64 chunkCap=4*MiB;
    QByteArray buf;if(length)buf.resize(int(qMin<U64>(length,chunkCap)));
    U64 remaining=length;report(progress,phase,0,length);
    while(remaining){
      const qint64 want=qint64(qMin<U64>(remaining,U64(buf.size())));
      const qint64 got=f.read(buf.data(),want);require(got>0,"Truncated segment");noteRead(f,U64(got));
      const char*raw=buf.constData();
      if(spec){
        if(spec->dtype=="F8_E4M3"){for(qint64 i=0;i<got;++i)require(uchar(raw[i])>0&&uchar(raw[i])<127,"Invalid NVFP4 scale");}
        else if(spec->dtype=="U8"&&spec->role.endsWith(".weight_scale")){for(qint64 i=0;i<got;++i)require(uchar(raw[i])!=255,"Invalid MXFP4 E8M0 scale");}
        else if(spec->dtype!="U8"){int unit=safeType(spec->dtype).unit;require(got%unit==0,"Unaligned scalar chunk");const bool scale=!spec->role.endsWith(".weight");
          for(qint64 i=0;i<got;i+=unit){double v=decode(reinterpret_cast<const uchar*>(raw+i),spec->dtype);require(std::isfinite(v)&&(!scale||v>0),"Nonfinite weight or invalid scalar scale");}}
      }
      if(h1){h1->addData(raw,int(got));noteSha(U64(got));}
      if(h2){h2->addData(raw,int(got));noteSha(U64(got));}
      if(prefix&&U64(prefix->size())<prefixBytes)prefix->append(raw,int(qMin<U64>(U64(got),prefixBytes-U64(prefix->size()))));
      if(out){require(out->write(raw,got)==got,"Archive write failed");noteWrite(U64(got));}
      remaining-=U64(got);report(progress,phase,length-remaining,length);
    }
}
QString hashSegment(QFile&f,U64 start,U64 length,const Spec*spec=nullptr,QIODevice*out=nullptr,const Progress&progress={},const QString&phase="Hashing local data",QByteArray*prefix=nullptr,U64 prefixBytes=0,QCryptographicHash*secondary=nullptr){
    QCryptographicHash h(QCryptographicHash::Sha256);
    streamSegment(f,start,length,spec,out,progress,phase,&h,secondary,prefix,prefixBytes);
    return QString::fromLatin1(h.result().toHex());
}
#include "engines/transfer/derived-reader.inc"
#include "engines/kimi/source/kimi-capsule-reader.inc"
#include "engines/kimi/kimi-coordinate-map.inc"
#include "engines/kimi/routing/kimi-wrapper-reader.inc"
#include "engines/kimi/routing/kimi-mixture-reader.inc"
Model moexModel(QFile&f,Model m,const Progress&progress,QCryptographicHash*fullFileSha=nullptr){
    require(m.fileBytes>=65&&m.fileBytes<=MaxExactJson,"Archive size outside v2 limits");auto pre=exact(f,0,64);require(pre.left(8)==QByteArray("MOEX\x02\0\0\0",8),"Expected WeightLab MOEX v2");
    require(std::all_of(pre.begin()+44,pre.end(),[](char v){return v==0;}),"Unsupported MOEX flags");
    U64 n=qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(pre.constData()+8));require(n>=1&&n<=MiB&&n<=m.fileBytes-64,"Invalid MOEX manifest length");
    auto manifest=exact(f,64,n);if(fullFileSha){fullFileSha->addData(pre);fullFileSha->addData(manifest);noteSha(U64(pre.size())+U64(manifest.size()));}auto sha=QString::fromLatin1(pre.mid(12,32).toHex());require(digest(manifest)==sha,"Manifest SHA-256 mismatch");auto o=object(manifest);fields(o,{"schema","source","slot","contract","chunks"});
    require(o["schema"].toString()=="weightlab.moex/2"&&o["source"].isObject(),"Wrong manifest schema");auto b=parseBinding(o["source"].toObject());int slot=int(integer(o["slot"],0,b.count-1,"slot"));
    require(o["contract"].isObject()&&o["contract"].toObject()==object(contract(b)),"Wrong MOEX graph contract");auto es=specs(b);auto actual=o["chunks"].toArray();require(es.size()==actual.size(),"Missing expert dependencies");
    U64 offset=0,base=64+n;m.headerBytes=base;for(int i=0;i<es.size();i++){auto s=es[i];require(actual[i].isObject(),"Bad chunk");auto c=actual[i].toObject();fields(c,{"role","dtype","shape","length","offset","sha256"});require(c["role"].toString()==s.role&&c["dtype"].toString()==s.dtype&&shape(c["shape"])==s.shape&&integer(c["length"],1,MaxExactJson,"length")==s.size&&integer(c["offset"],0,MaxExactJson,"offset")==offset,"Wrong chunk layout or range");
      U64 absolute=add(base,offset,"chunk");require(hashSegment(f,absolute,s.size,&s,nullptr,progress,"Verifying "+s.role,nullptr,0,fullFileSha)==hexHash(c["sha256"]),"Chunk digest mismatch: "+s.role);
      Tensor t;t.name=s.role;t.dtype=s.dtype;t.role=s.role.endsWith(".weight")?"Expert":"Scale";t.scope="Portable expert";t.roleEvidence="Verified MOEX manifest role";t.shape=s.shape;t.layer=b.layer;t.expert=slot;t.unitBytes=safeType(t.dtype).unit;t.elements=product(t.shape);t.offset=absolute;t.bytes=s.size;m.tensors<<t;offset=add(offset,s.size,"archive payload");
    }require(base+offset==m.fileBytes,"Trailing MOEX payload");m.format="MOEX v2";m.architecture=b.source["profile"]==ArchiveOnlyProfile?"Export-only SwiGLU expert":"Bound SwiGLU expert";if(b.source["profile"]==ArchiveOnlyProfile)m.provenance="Verified archive payload · export-only source · no router/target edit";m.verifiedArchive=true;m.manifestHash=sha;m.archiveManifest=o;return m;
}
QString canonicalFilePathOrAbs(const QString& path){
    QFileInfo info(path);
    const QString canon=info.canonicalFilePath();
    return canon.isEmpty()?info.absoluteFilePath():canon;
}
qint64 fileMetadataChangeMs(const QFile& f){
    const QDateTime dt=f.fileTime(QFileDevice::FileMetadataChangeTime);
    return dt.isValid()?dt.toMSecsSinceEpoch():std::numeric_limits<qint64>::min();
}
Model readModelOpen(QFile&f,const QString&path,const Progress&progress,QCryptographicHash*fullFileSha=nullptr){
    require(f.size()>=8,"File is too small");Model m;m.path=QFileInfo(path).absoluteFilePath();m.canonicalPath=canonicalFilePathOrAbs(path);m.filename=QFileInfo(path).fileName();m.fileBytes=U64(f.size());m.modifiedMs=f.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch();m.metadataChangeMs=fileMetadataChangeMs(f);m.provenance="Local file · no runtime inference";
    auto first=exact(f,0,8);if(first.startsWith("GGUF"))m=ggufModel(f,m,progress);else if(first==QByteArray("MOEX\x06\0\0\0",8))m=readKimiMixtureModel(f,m,progress);else if(first==QByteArray("MOEX\x05\0\0\0",8))m=readKimiWrapperModel(f,m,progress);else if(first==QByteArray("MOEX\x04\0\0\0",8))m=readKimiCapsuleModel(f,m,progress);else if(first==QByteArray("MOEX\x03\0\0\0",8))m=readDerivedModel(f,m,progress);else if(first.startsWith("MOEX"))m=moexModel(f,m,progress,fullFileSha);else m=safeModel(f,m,progress);require(U64(f.size())==m.fileBytes&&f.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()==m.modifiedMs&&fileMetadataChangeMs(f)==m.metadataChangeMs,"Source changed during inspection");
    m.headerHash=hashSegment(f,0,m.headerBytes,nullptr,nullptr,progress,"Pinning header identity");if(m.kimiLatentCapsule||m.kimiResidualWrapper||m.kimiMixture){const auto header=exact(f,0,m.headerBytes),raw=header.mid(64);require(digest(header)==m.headerHash&&digest(raw)==m.manifestHash&&header.left(64)==(m.kimiMixture?kimiMixturePrefix(raw):m.kimiResidualWrapper?kimiWrapperPrefix(raw):kimiCapsulePrefix(raw))&&object(raw)==m.archiveManifest,"Portable Kimi header changed while pinning");}require(U64(f.size())==m.fileBytes&&f.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()==m.modifiedMs&&fileMetadataChangeMs(f)==m.metadataChangeMs,"Source changed during inspection");m.verifiedMetadata=!m.headerHash.isEmpty();m.verifiedArchiveChunks=m.verifiedArchive||m.derivedOperator||m.kimiLatentCapsule||m.kimiResidualWrapper||m.kimiMixture;m.index();m.readOnlySourceShard=knownOlmoeShardCandidate(m);if(m.readOnlySourceShard){m.architecture="OLMoE partial checkpoint";m.provenance="Third shard header matched · export verifies complete shard bytes · not the whole checkpoint";}return m;
}
}
void setIoMetrics(IoMetrics*sink){gIoMetrics=sink;}
IoMetrics* ioMetrics(){return gIoMetrics;}
QString shapeString(const QVector<U64>&s){QStringList out;for(auto x:s)out<<QString::number(x);return "["+out.join(" × ")+"]";}
QString humanBytes(U64 n){const char* units[]={"B","KiB","MiB","GiB","TiB","PiB"};double d=double(n);int i=0;while(d>=1024&&i<5){d/=1024;++i;}return QString::number(d,'f',i?2:0)+" "+units[i];}
QString humanCount(U64 n){if(n>=1000000000)return QString::number(double(n)/1e9,'f',2)+"B";if(n>=1000000)return QString::number(double(n)/1e6,'f',2)+"M";if(n>=1000)return QString::number(double(n)/1000.,'f',2)+"K";return QString::number(n);}
#include "inspection/scoped-index.inc"

#include "inspection/shard-inspection.inc"
Model loadModel(const QString&path,const Progress&progress){
    if(path.endsWith(".safetensors.index.json",Qt::CaseInsensitive))return readShardedModel(path,progress);
    QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));return readModelOpen(f,path,progress);
}
Sample sample(const Model&m,int i,int limit,const Progress&progress,SampleVerifyMode mode){
    require(!m.stale,"Source changed; reopen before sampling");require(i>=0&&i<m.tensors.size(),"No selected tensor");limit=qBound(1,limit,16384);const auto&t=m.tensors[i];
    if(!m.shards.isEmpty()){
        require(t.shard>=0&&t.shard<m.shards.size(),"Invalid shard selection");
        QFile index(m.path);
        const bool indexCanonOk=m.canonicalPath.isEmpty()||canonicalFilePathOrAbs(m.path)==m.canonicalPath;
        const bool indexStatOk=index.open(QIODevice::ReadOnly)&&indexCanonOk&&U64(index.size())==m.indexBytes
            &&index.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()==m.modifiedMs
            &&fileMetadataChangeMs(index)==m.metadataChangeMs;
        if(!indexStatOk){m.clearVerificationCache();throw Error("Shard index changed; reopen");}
        const bool useCache=(mode==SampleVerifyMode::CachedStat)&&m.verifiedMetadata&&!m.headerHash.isEmpty();
        if(!useCache){
            if(hashSegment(index,0,m.indexBytes,nullptr,nullptr,progress,"Rechecking local index")!=m.headerHash){
                m.clearVerificationCache();throw Error("Shard index changed; reopen");
            }
        }
        const auto&part=m.shards[t.shard];
        try{
            require(localShardPath(m.path,part.name)==part.path,"Shard path changed; reopen");
        }catch(...){m.clearVerificationCache();throw;}
        Model one;one.path=part.path;one.canonicalPath=part.path;one.format="SafeTensors";one.headerHash=part.headerHash;one.headerBytes=part.headerBytes;
        one.fileBytes=part.bytes;one.modifiedMs=part.modifiedMs;one.metadataChangeMs=part.metadataChangeMs;one.verifiedMetadata=useCache&&part.verifiedMetadata;
        one.tensors.append(t);
        try{
            Sample s=sample(one,0,limit,progress,mode);
            if((!m.canonicalPath.isEmpty()&&canonicalFilePathOrAbs(m.path)!=m.canonicalPath)
                ||U64(index.size())!=m.indexBytes
                ||index.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()!=m.modifiedMs
                ||fileMetadataChangeMs(index)!=m.metadataChangeMs){
                m.clearVerificationCache();throw Error("Shard index changed; reopen");
            }
            return s;
        }catch(...){m.clearVerificationCache();throw;}
    }
    QFile f(m.path);
    if(!f.open(QIODevice::ReadOnly)){m.clearVerificationCache();throw Error(readError(m.path));}
    const bool canonicalOk=m.canonicalPath.isEmpty()||canonicalFilePathOrAbs(m.path)==m.canonicalPath;
    if(!canonicalOk||U64(f.size())!=m.fileBytes
        ||f.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()!=m.modifiedMs
        ||fileMetadataChangeMs(f)!=m.metadataChangeMs){
        m.clearVerificationCache();throw Error("Source changed; reopen");
    }
    const bool isArchive=m.verifiedArchive||m.derivedOperator||m.kimiLatentCapsule||m.kimiResidualWrapper||m.kimiMixture;
    const bool useCachedHeader=(mode==SampleVerifyMode::CachedStat)&&m.verifiedMetadata&&!m.headerHash.isEmpty();
    const bool useCachedChunk=useCachedHeader&&m.verifiedArchiveChunks;
    if(!useCachedHeader){
        if(hashSegment(f,0,m.headerBytes,nullptr,nullptr,progress,"Checking source header")!=m.headerHash){
            m.clearVerificationCache();throw Error("Source header changed; reopen");
        }
    }
    Sample s;s.rawBytes=m.kimiLatentCapsule||((m.kimiResidualWrapper||m.kimiMixture)&&t.dtype=="U8")||t.blockElements!=1||!nativeScalar(t.dtype);
    s.rehashed=!useCachedHeader||(isArchive&&!useCachedChunk);
    int unit=s.rawBytes?1:t.unitBytes;
    U64 count=qMin<U64>(U64(limit),t.bytes/U64(unit));
    QByteArray b;
    if(isArchive&&!useCachedChunk){
        const auto chunks=m.archiveManifest["chunks"].toArray();require(i<chunks.size(),"Missing original chunk manifest");
        QString expected=hexHash(chunks[i].toObject()["sha256"]);
        // Capture the preview prefix from the exact same stream that is hashed, never reread unverified bytes.
        if(hashSegment(f,t.offset,t.bytes,nullptr,nullptr,progress,"Rechecking expert chunk",&b,count*unit)!=expected){
            m.clearVerificationCache();throw Error("MOEX payload changed; reopen");
        }
    }else b=exact(f,t.offset,count*unit);
    if((!m.canonicalPath.isEmpty()&&canonicalFilePathOrAbs(m.path)!=m.canonicalPath)
        ||U64(f.size())!=m.fileBytes
        ||f.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()!=m.modifiedMs
        ||fileMetadataChangeMs(f)!=m.metadataChangeMs){
        m.clearVerificationCache();throw Error("Source changed during preview; reopen");
    }
    s.values.reserve(int(count));
    for(U64 j=0;j<count;j++){auto p=reinterpret_cast<const uchar*>(b.constData()+j*unit);double v=s.rawBytes?double(*p):decode(p,t.dtype);if(!std::isfinite(v))s.nonFinite++;s.values<<v;}
    s.description=QString("%1 exact %2 of %3 (prefix; not full statistics)").arg(count).arg(s.rawBytes?"raw bytes":"scalar values").arg(s.rawBytes?t.bytes:t.elements);return s;
}
Binding readBinding(const QString&path){QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));require(f.size()>0&&f.size()<=qint64(MiB),"Binding too large");return parseBinding(object(f.readAll()));}
QString hashFile(const QString&path,const Progress&progress){QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));auto size=U64(f.size());auto result=hashSegment(f,0,size,nullptr,nullptr,progress,"Checking file SHA-256");require(U64(f.size())==size,"File size changed while hashing");return result;}
ExportResult exportExpertMoex(const Model&opened,const Binding&b,int slot,const QString&destination,const Progress&progress){
    require(!opened.stale,"Source changed; reopen before export");require(slot>=0&&slot<b.count,"Requested expert slot absent");require(opened.format=="SafeTensors","Only bound single-file SafeTensors supports MOEX v2 export");
    QFileInfo proposed(destination);require(!proposed.exists()&&!proposed.isSymLink()&&proposed.absoluteFilePath()!=opened.path,"Destination exists or is source; no overwrite");
    require(destination.endsWith(".moex",Qt::CaseInsensitive),"Destination must use .moex");
    // Parse and hash the same open file handle used for single-pass chunk extraction. No path re-open race.
    QFile src(opened.path);require(src.open(QIODevice::ReadOnly),readError(opened.path));Model m=readModelOpen(src,opened.path,progress);require(m.format=="SafeTensors"&&m.fileBytes<=MaxExactJson,"Portable checkpoint exceeds 64-bit JSON limit");
    require(!m.readOnlySourceShard||(b.source["profile"]==ArchiveOnlyProfile&&b.sha==OlmoeShard&&b.source["router"]=="softmax-topk-no-renorm"&&b.source["checkpoint"]==QString("allenai/OLMoE-1B-7B-0924/")+OlmoeFile&&b.source["revision"]==OlmoeRevision&&b.source["basisSha256"]==digest(QByteArray("weightlab.pinned-export-only-shard/1:")+OlmoeShard)&&b.hidden==2048&&b.intermediate==1024&&b.count==64&&b.source["topK"]==8&&b.precision=="BF16"&&b.layout=="split"&&b.layer>=12&&b.layer<=15),"This source is a partial OLMoE shard; select the verified export-only workflow");
    require(!QFileInfo::exists(destination)&&QFileInfo(destination).absoluteFilePath()!=m.path,"Destination exists or is source; no overwrite");
    require(destination.endsWith(".moex",Qt::CaseInsensitive),"Destination must use .moex");
    auto es=boundSlot(m,b,slot);
    QVector<U64> relativeOffsets(es.size());U64 totalPayload=0;
    for(int j=0;j<es.size();++j){relativeOffsets[j]=totalPayload;totalPayload=add(totalPayload,es[j].size,"payload");}
    QVector<int> order(es.size());for(int j=0;j<es.size();++j)order[j]=j;
    std::sort(order.begin(),order.end(),[&](int i,int j){return es[i].offset<es[j].offset;});
    QTemporaryFile payloadStage(QFileInfo(destination).absolutePath()+"/.weightlab-payload-XXXXXX");
    require(payloadStage.open(),"Cannot create private archive payload stage");
    require(payloadStage.resize(qint64(totalPayload)),"Cannot initialize archive payload stage");
    QCryptographicHash srcFullSha(QCryptographicHash::Sha256);U64 cursor=0;
    for(int idx:order){auto&s=es[idx];require(s.offset>=cursor&&s.offset<=m.fileBytes&&s.size<=m.fileBytes-s.offset,"Overlapping or out-of-bounds expert chunk");
      if(s.offset>cursor)streamSegment(src,cursor,s.offset-cursor,nullptr,nullptr,progress,"Verifying bound input",&srcFullSha);
      require(payloadStage.seek(qint64(relativeOffsets[idx])),"Cannot seek archive payload stage");
      s.hash=hashSegment(src,s.offset,s.size,&s,&payloadStage,progress,"Checking "+s.role,nullptr,0,&srcFullSha);cursor=s.offset+s.size;}
    if(m.fileBytes>cursor)streamSegment(src,cursor,m.fileBytes-cursor,nullptr,nullptr,progress,"Verifying bound input",&srcFullSha);
    require(QString::fromLatin1(srcFullSha.result().toHex())==b.sha&&U64(src.size())==m.fileBytes,"Checkpoint digest does not match binding");
    require(payloadStage.flush(),"Payload stage flush failed");
    QByteArray chunks="[";for(int j=0;j<es.size();j++){const auto&s=es[j];if(j)chunks+=',';
      chunks+=ordered({{"role",serialize(s.role)},{"dtype",serialize(s.dtype)},{"shape",serialize(shapeJson(s.shape))},{"length",QByteArray::number(s.size)},{"offset",QByteArray::number(relativeOffsets[j])},{"sha256",serialize(s.hash)}});}chunks+=']';
    auto manifest=ordered({{"schema",serialize("weightlab.moex/2")},{"source",bindingBytes(b)},{"slot",QByteArray::number(slot)},{"contract",contract(b)},{"chunks",chunks}});
    require(U64(manifest.size())<=MiB,"Manifest exceeds bound");QByteArray head(64,'\0');head.replace(0,8,QByteArray("MOEX\x02\0\0\0",8));qToLittleEndian<quint32>(quint32(manifest.size()),reinterpret_cast<uchar*>(head.data()+8));head.replace(12,32,rawHash(manifest));
    QTemporaryFile temp(QFileInfo(destination).absolutePath()+"/.weightlab-stage-XXXXXX");require(temp.open(),"Cannot create private archive stage");
    require(temp.write(head)==head.size()&&temp.write(manifest)==manifest.size(),"Cannot write archive header");noteWrite(U64(head.size())+U64(manifest.size()));
    streamSegment(payloadStage,0,totalPayload,nullptr,&temp,progress,"Copying archive payload");
    payloadStage.close();payloadStage.remove();
    require(temp.flush(),"Flush failed");QString tempPath=temp.fileName();temp.close();
    QString manifestHash,fileSha;U64 archiveBytes=0;
    {QFile verify(tempPath);require(verify.open(QIODevice::ReadOnly),readError(tempPath));QCryptographicHash stageSha(QCryptographicHash::Sha256);
     Model verified=readModelOpen(verify,tempPath,progress,&stageSha);require(verified.verifiedArchive&&verified.tensors.size()==es.size()&&U64(verify.size())==verified.fileBytes,"Stage readback failed");
     manifestHash=verified.manifestHash;archiveBytes=verified.fileBytes;fileSha=QString::fromLatin1(stageSha.result().toHex());}
    report(progress,"Committing new archive",1,1);// QTemporaryFile::close() may retain its native handle. Rename through the
    // owning engine (not a second QFile) so Windows can release that handle.
    // QTemporaryFile::rename fails when the destination already exists.
    require(!QFileInfo::exists(destination), "Destination appeared before commit; no overwrite");
    require(temp.rename(destination), "Cannot commit verified archive: " + temp.errorString());
    temp.setAutoRemove(false);
    return {destination,manifestHash,fileSha,archiveBytes,int(es.size())};
}
void exportBinaryPage(const Model&m,const BinaryPage&page,const Progress&progress){
    require(binaryPageBytes(m,page.index,page.start)==page.before,"Page changed. Reopen the checkpoint.");
    const auto&t=m.tensors[page.index];
    require(binaryWritable(m,t) && page.before.size()==page.after.size() && page.after!=page.before,
            "Expected a modified floating-point page.");
    const int unit=t.dtype=="F32"?4:2;
    require(page.after.size()%unit==0,"Partial scalar.");
    for(int i=0;i<page.after.size();i+=unit){
        if(page.before.mid(i,unit)==page.after.mid(i,unit))continue;
        const auto word=unit==4?qFromLittleEndian<quint32>(page.after.constData()+i):
            quint32(qFromLittleEndian<quint16>(page.after.constData()+i));
        const quint32 mask=unit==4?0x7f800000u:(t.dtype=="BF16"?0x7f80u:0x7c00u);
        require((word&mask)!=mask,"The edit creates infinity or NaN. Choose a finite value.");
    }
    const QFileInfo dest(page.destination);
    require(dest.suffix().compare("safetensors",Qt::CaseInsensitive)==0 &&
            !dest.exists() && !dest.isSymLink(),"Choose a new .safetensors path.");
    QFile source(m.path);
    require(source.open(QIODevice::ReadOnly),"Cannot read source.");
    checkBinaryFile(m,source);
    QTemporaryFile staged(dest.absolutePath()+"/.weightlab-XXXXXX");
    require(staged.open(),"Cannot stage a new file.");
    const U64 offset=t.offset+page.start;
    const U64 editLen=U64(page.after.size());
    QCryptographicHash header(QCryptographicHash::Sha256),expected(QCryptographicHash::Sha256);
    streamSegment(source,0,m.headerBytes,nullptr,&staged,progress,"Writing edited copy",&header,&expected);
    if(offset>m.headerBytes)streamSegment(source,m.headerBytes,offset-m.headerBytes,nullptr,&staged,progress,"Writing edited copy",&expected);
    require(exact(source,offset,editLen)==page.before,"Source changed during copy.");
    require(staged.write(page.after)==page.after.size(),"Cannot write copy. Check free disk space.");
    noteWrite(editLen);
    expected.addData(page.after);
    noteSha(editLen);
    if(m.fileBytes>offset+editLen)streamSegment(source,offset+editLen,m.fileBytes-(offset+editLen),nullptr,&staged,progress,"Writing edited copy",&expected);
    checkBinaryFile(m,source);
    require(QString::fromLatin1(header.result().toHex())==m.headerHash,"Source header changed.");
    require(staged.flush(),"Cannot read back the staged copy.");
    QCryptographicHash actual(QCryptographicHash::Sha256);
    streamSegment(staged,0,m.fileBytes,nullptr,nullptr,progress,"Verifying copy",&actual);
    require(actual.result()==expected.result() && U64(staged.size())==m.fileBytes,"Copy verification failed.");
    require(staged.rename(page.destination),"Cannot publish this copy. Choose a new path.");
    staged.setAutoRemove(false);
}
#include "engines/transfer/sharded-cow.inc"
#include "engines/transfer/transfer-impl.inc"
#include "inspection/reindex-impl.inc"
#include "engines/models/granite-preset.inc"
#include "engines/models/olmoe-export.inc"
#include "engines/models/olmoe-coverage.inc"
#include "engines/routing/observed-routes-core.inc"
#include "catalog/evidence-core.inc"
#include "engines/transfer/materialize.inc"
#include "catalog/catalog-core.inc"
#include "engines/transfer/probe-core.inc"
#include "engines/transfer/width-study-core.inc"
#include "engines/transfer/coordinate-projection.inc"
#include "engines/transfer/derived-export.inc"
#include "inspection/expert-orbit-core.inc"
#include "engines/routing/routed-lab.inc"
#include "engines/scoring/causal-replay-core.inc"
#include "engines/scoring/full-score-core.inc"
#include "inspection/quant-lens-core.inc"
#include "engines/transfer/expert-interchange.inc"
#include "engines/kimi/source/kimi-preflight-core.inc"
#include "engines/kimi/routing/kimi-block-core.inc"
#include "engines/kimi/source/kimi-latent-core.inc"
#include "engines/kimi/source/kimi-capsule-core.inc"
#include "engines/kimi/kimi-residual-core.inc"
#include "engines/kimi/kimi-budget-core.inc"
#include "engines/kimi/kimi-asymptote.inc"
#include "engines/models/qwen36-source-core.inc"
#include "engines/kimi/routing/kimi-wrapper-core.inc"
#include "engines/kimi/routing/kimi-mixture-core.inc"
#include "engines/kimi/routing/kimi-wrapper-receiver-core.inc"
#include "engines/kimi/kimi-local-fold-core.inc"
}
