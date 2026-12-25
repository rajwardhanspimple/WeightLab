// Only exact neutral-channel changes to bias-free SwiGLU weights. This does
// not infer an unknown hidden-space basis or approximate nonzero channels.
namespace {
struct WidthPlan {QVector<int> map,partner;QJsonArray omitted,folds;QString error;int needed=-1,inertFound=-1;};
#include "exact-channel-fold.inc"
bool isZeroWord(const uchar*p,int unit){return unit==4?(qFromLittleEndian<quint32>(p)&0x7fffffffU)==0:(qFromLittleEndian<quint16>(p)&0x7fffU)==0;}
QByteArray checkedProjection(QFile&archive,const Tensor&t,const QString&sha,const Progress&progress){
    require(t.bytes<=32*MiB,"Width transport limit: 32 MiB per projection");report(progress,"Reading width witness projection",0,t.bytes);
    auto data=exact(archive,t.offset,t.bytes);require(QString::fromLatin1(QCryptographicHash::hash(data,QCryptographicHash::Sha256).toHex())==sha,"Width donor changed since verification");
    report(progress,"Reading width witness projection",t.bytes,t.bytes);return data;
}
WidthPlan neutralWidthPlan(QFile&archive,const Model&am,const Binding&source,const Binding&target,const Progress&progress){
    WidthPlan r;const int n=source.intermediate,m=target.intermediate,hidden=source.hidden;
    if(qMax(n,m)>16384){r.error="Width transport is bounded to 16,384 intermediate channels.";return r;}
    const int unit=source.precision=="F32"?4:2;
    if(U64(qMax(n,m))*U64(hidden)*U64(unit)>32*MiB){r.error="Width transport limit: 32 MiB per projection in both layouts.";return r;}
    if(m>=n){for(int i=0;i<m;++i)r.map<<((i<n)?i:-1);return r;}
    QVector<quint8> reason(n,0);const auto chunks=am.archiveManifest["chunks"].toArray();int seen=0;
    for(int ti=0;ti<am.tensors.size();++ti){
        const auto&t=am.tensors[ti];const bool down=t.name=="down.weight";
        const int flag=down?4:t.name=="gate.weight"?1:t.name=="up.weight"?2:0;
        require(flag&&!(seen&flag)&&t.dtype==source.precision,"Width transport requires exactly three unquantized projection roles");seen|=flag;
        const auto blob=checkedProjection(archive,t,hexHash(chunks[ti].toObject()["sha256"]),progress);const auto*p=reinterpret_cast<const uchar*>(blob.constData());
        QVector<quint8> allZero(n,1);const int rows=down?hidden:n,cols=down?n:hidden;
        require(t.shape==QVector<U64>{U64(rows),U64(cols)}&&U64(blob.size())==U64(rows)*cols*unit,"Source width geometry disagrees with graph");
        for(int row=0;row<rows;++row){
            if(!(row&255))report(progress,"Proving neutral channels",row,rows);
            for(int col=0;col<cols;++col){int ix=down?col:row;const auto*word=p+(row*cols+col)*unit;require(std::isfinite(decode(word,source.precision)),"Nonfinite source coefficient cannot certify a channel map");if(!isZeroWord(word,unit))allZero[ix]=0;}
        }
        for(int i=0;i<n;++i)if(allZero[i])reason[i]|=flag;
    }
    require(seen==7,"Missing SwiGLU weight role");
    int needed=n-m;r.inertFound=0;QVector<bool> drop(n,false);r.partner=QVector<int>(n,-1);for(int j=0;j<n;j++)if(reason[j])r.inertFound++;
    // Stable canonical map: remove highest eligible coordinates first, never
    // reorder surviving channels or use a magnitude threshold.
    for(int i=n-1;i>=0&&needed;--i)if(reason[i]){drop[i]=true;--needed;}
    if(needed){QVector<QByteArray> roles(3);for(int ti=0;ti<am.tensors.size();++ti){const auto&t=am.tensors[ti];int index=t.name=="gate.weight"?0:t.name=="up.weight"?1:2;roles[index]=checkedProjection(archive,t,hexHash(chunks[ti].toObject()["sha256"]),progress);}foldIdenticalPairs(roles[0],roles[1],roles[2],source.precision,n,hidden,drop,needed,r,progress);}
    if(needed){r.needed=needed;r.error=QString("Need %1 more provably neutral channels or exactly foldable duplicate pairs; nonmatching live channels cannot be truncated.").arg(needed);return r;}
    for(int i=0;i<n;++i){
        if(!drop[i]){r.map<<i;continue;}
        QStringList witnesses;if(reason[i]&1)witnesses<<"zero gate row";if(reason[i]&2)witnesses<<"zero up row";if(reason[i]&4)witnesses<<"zero down column";
        if(!witnesses.isEmpty())r.omitted.append(QJsonObject{{"source",i},{"proof",QJsonArray::fromStringList(witnesses)}});
    }
    return r;
}
QString mapWidthProjection(QFile&archive,const Tensor&t,const Spec&d,const WidthPlan&w,int n,int hidden,
        const QString&sha,QIODevice*out,const Progress&progress,QCryptographicHash*secondary=nullptr){
    const bool down=t.name=="down.weight";const int m=w.map.size(),unit=t.dtype=="F32"?4:2;
    const auto data=checkedProjection(archive,t,sha,progress);
    require(t.shape==(down?QVector<U64>{U64(hidden),U64(n)}:QVector<U64>{U64(n),U64(hidden)})&&
            d.shape==(down?QVector<U64>{U64(hidden),U64(m)}:QVector<U64>{U64(m),U64(hidden)})&&
            U64(data.size())==U64(n)*hidden*unit&&d.size==U64(m)*hidden*unit,"Width projection axes mismatch");
    const int rows=down?hidden:m,cols=down?m:hidden;
    QByteArray row(cols*unit,0);QCryptographicHash digest(QCryptographicHash::Sha256);
    for(int r=0;r<rows;++r){
        if(!(r&255))report(progress,out?"Staging exact channel mapping":"Checking exact channel mapping",r,rows);
        if(!down){const int old=w.map[r];if(old<0)row.fill(0);else std::memcpy(row.data(),data.constData()+old*hidden*unit,size_t(row.size()));}
        else for(int c=0;c<m;++c){const int old=w.map[c];char*p=row.data()+c*unit;if(old<0)std::memset(p,0,size_t(unit));else if(!w.partner.isEmpty()&&w.partner[old]>=0){const auto*base=reinterpret_cast<const uchar*>(data.constData())+r*n*unit;require(exactDownSum(base+old*unit,base+w.partner[old]*unit,t.dtype,reinterpret_cast<uchar*>(p)),"Fold sum changed after planning");}else std::memcpy(p,data.constData()+(r*n+old)*unit,size_t(unit));}
        digest.addData(row);noteSha(U64(row.size()));if(secondary){secondary->addData(row);noteSha(U64(row.size()));}if(out){require(out->write(row)==row.size(),"Cannot stage mapped row");noteWrite(U64(row.size()));}
    }
    return QString::fromLatin1(digest.result().toHex());
}
}
