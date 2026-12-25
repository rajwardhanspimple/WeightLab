// Finite IEEE binary32 -> binary16/bfloat16, round-to-nearest, ties-to-even;
// the caller rejects outputs that do not remain finite. All on-disk words LE.
namespace {
constexpr quint32 roundRightEven(quint32 x, unsigned shift){
    const quint32 q=x>>shift, half=quint32(1)<<(shift-1), low=x&((quint32(1)<<shift)-1);
    return q+(low>half||(low==half&&(q&1)));
}
constexpr quint16 bfloatWord(quint32 u){
    return quint16((u+0x7fffu+((u>>16)&1u))>>16);
}
constexpr quint16 halfWord(quint32 u){
    const quint16 sign=quint16((u>>16)&0x8000u);
    const int e=int((u>>23)&255)-127;const quint32 frac=u&0x7fffffu;
    if(e>15)return sign|0x7c00;
    if(e< -25)return sign; // below half a minimum subnormal
    if(e< -14)return sign|quint16(roundRightEven(0x800000u|frac,unsigned(-e-1)));
    return sign|quint16(((e+15)<<10)+roundRightEven(frac,13));
}
static_assert(bfloatWord(0x3f808000)==0x3f80&&bfloatWord(0x3f818000)==0x3f82&&bfloatWord(0x80000000)==0x8000);
static_assert(halfWord(0x3f801000)==0x3c00&&halfWord(0x3f803000)==0x3c02);
static_assert(halfWord(0x80000000)==0x8000&&halfWord(0x33000000)==0&&halfWord(0x33000001)==1);
static_assert(halfWord(0x387fc000)==0x03ff&&halfWord(0x38800000)==0x0400);
static_assert(halfWord(0x477fe000)==0x7bff&&halfWord(0x477ff000)==0x7c00);
struct NumericCopy{QString hash;double maxError=0;U64 rounded=0;bool overflow=false;};
NumericCopy convertProjection(QFile&input,const Tensor&t,const Spec&dst,const QString&sourceDigest,
        QIODevice*out,const Progress&progress,QCryptographicHash*secondary=nullptr){
    constexpr U64 limit=32*MiB;
    require(t.bytes<=limit&&dst.size<=limit,"Canonical conversion limit: 32 MiB per projection");
    const int from=safeType(t.dtype).unit,to=safeType(dst.dtype).unit;
    require(t.bytes%from==0&&dst.size%to==0&&t.bytes/from==dst.size/to,"Incompatible scalar counts");
    require(t.offset<=U64(input.size())&&t.bytes<=U64(input.size())-t.offset&&input.seek(t.offset),"Invalid source projection range");
    NumericCopy result;QCryptographicHash oldHash(QCryptographicHash::Sha256),newHash(QCryptographicHash::Sha256);
    const U64 total=t.bytes/from;const QString phase=out?"Staging converted projection":"Checking numeric conversion";
    report(progress,phase,0,total);
    for(U64 pos=0;pos<total;){
        const int count=int(qMin<U64>(total-pos,32768));
        const QByteArray in=input.read(count*from);require(in.size()==count*from,"Truncated source projection");noteRead(input,U64(in.size()));oldHash.addData(in);noteSha(U64(in.size()));
        QByteArray converted(count*to,Qt::Uninitialized);auto*w=reinterpret_cast<uchar*>(converted.data());
        const auto*r=reinterpret_cast<const uchar*>(in.constData());
        for(int i=0;i<count;++i){
            const double x=decode(r+i*from,t.dtype);require(std::isfinite(x),"Non-finite source value");
            const float f=float(x);quint32 bits;std::memcpy(&bits,&f,sizeof bits);
            if(dst.dtype=="F32")qToLittleEndian<quint32>(bits,w+i*to);
            else qToLittleEndian<quint16>(dst.dtype=="BF16"?bfloatWord(bits):halfWord(bits),w+i*to);
            const double y=decode(w+i*to,dst.dtype);
            if(!std::isfinite(y)){result.overflow=true;return result;}
            const double err=std::abs(y-x);result.maxError=qMax(result.maxError,err);
            if(err!=0)++result.rounded;
        }
        newHash.addData(converted);noteSha(U64(converted.size()));if(secondary){secondary->addData(converted);noteSha(U64(converted.size()));}if(out){require(out->write(converted)==converted.size(),"Cannot stage numeric projection");noteWrite(U64(converted.size()));}
        pos+=count;report(progress,phase,pos,total);
    }
    require(QString::fromLatin1(oldHash.result().toHex())==sourceDigest,"Archive projection changed since verification");
    result.hash=QString::fromLatin1(newHash.result().toHex());return result;
}
}
