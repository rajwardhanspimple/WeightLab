// Scale-aware decode and re-encode for FP4/NVFP4 (E2M1 + E4M3FN block16 + F32 scales),
// MXFP4 (E2M1 + E8M0 block32), and plain float (F32/F16/BF16) expert projections.
namespace {
double decodePositiveE4M3(int code){
    require(code>0&&code<127,"Invalid E4M3FN block scale byte");
    const int e=(code>>3)&15,m=code&7;
    return e?std::ldexp(double(8+m),e-10):std::ldexp(double(m),-9);
}
double decodeE2M1(int nibble){
    static constexpr double mag[8]={0.,0.5,1.,1.5,2.,3.,4.,6.};
    return (nibble&8)?-mag[nibble&7]:mag[nibble&7];
}
int encodeE2M1(double v){
    const int sign=v<0?8:0;
    const double a=std::abs(v);
    static constexpr double mag[8]={0.,0.5,1.,1.5,2.,3.,4.,6.};
    int best=0;double bestErr=std::abs(a-mag[0]);
    for(int i=1;i<8;++i){
        const double err=std::abs(a-mag[i]);
        if(err<bestErr||(err==bestErr&&(i&1)==0)){best=i;bestErr=err;}
    }
    return best==0?0:(sign|best);
}
int encodePositiveE4M3(double targetScale){
    // Choose smallest positive finite E4M3FN code (1..126) >= targetScale, or 126 if larger.
    if(targetScale<=0)return 1;
    for(int code=1;code<=126;++code){
        if(decodePositiveE4M3(code)>=targetScale)return code;
    }
    return 126;
}
struct DecodedProjection{
    U64 rows=0,cols=0;
    QVector<double> values;
    float inputScale=1.0f;
};
struct EncodedProjection{
    QMap<QString,QByteArray> roleBytes;
    QMap<QString,QString> roleHashes;
    double maxError=0;
    U64 rounded=0;
    bool overflow=false;
};
DecodedProjection decodeArchiveProjection(QFile&archive,const Model&archiveModel,const QString&proj,const QString&srcPrecision,U64 rows,U64 cols,const Progress&pg){
    constexpr U64 MaxQuantElements=16ULL*1024*1024;
    const U64 total=multiply(rows,cols,"quantized projection elements");
    require(total>0&&total<=MaxQuantElements,"Quantized conversion element count exceeds 16M limit");
    QMap<QString,QPair<Tensor,QString>> byRole;
    const auto chunks=archiveModel.archiveManifest["chunks"].toArray();
    for(int i=0;i<archiveModel.tensors.size();++i){
        const auto&t=archiveModel.tensors[i];
        byRole[t.name]={t,hexHash(chunks[i].toObject()["sha256"])};
    }
    auto readChecked=[&](const QString&role,const QString&expectedDtype)->QByteArray{
        require(byRole.contains(role),"Missing source role: "+role);
        const auto&pair=byRole.constFind(role).value();
        require(pair.first.dtype==expectedDtype,"Unexpected source dtype for "+role);
        QByteArray raw=exact(archive,pair.first.offset,pair.first.bytes);
        require(digest(raw)==pair.second,"Source archive chunk changed: "+role);
        return raw;
    };
    DecodedProjection out;out.rows=rows;out.cols=cols;out.values.resize(int(total));
    report(pg,"Decoding "+proj+" ("+srcPrecision+")",0,rows);
    if(srcPrecision=="F32"||srcPrecision=="F16"||srcPrecision=="BF16"){
        const QByteArray raw=readChecked(proj+".weight",srcPrecision);
        const int unit=safeType(srcPrecision).unit;
        require(U64(raw.size())==total*U64(unit),"Source float weight length mismatch");
        const auto*p=reinterpret_cast<const uchar*>(raw.constData());
        for(U64 i=0;i<total;++i){
            const double v=decode(p+i*unit,srcPrecision);
            require(std::isfinite(v),"Non-finite source weight in "+proj);
            out.values[int(i)]=v;
        }
        return out;
    }
    if(isFp4Precision(srcPrecision)){
        require(cols%16==0,"FP4/NVFP4 columns must be divisible by 16");
        const QByteArray packed=readChecked(proj+".weight","U8");
        const QByteArray bscale=readChecked(proj+".weight_scale","F8_E4M3");
        const QByteArray gscale=readChecked(proj+".weight_scale_2","F32");
        const QByteArray iscale=readChecked(proj+".input_scale","F32");
        require(U64(packed.size())==rows*(cols/2)&&U64(bscale.size())==rows*(cols/16)&&gscale.size()==4&&iscale.size()==4,"FP4/NVFP4 chunk size mismatch");
        const double global=decode(reinterpret_cast<const uchar*>(gscale.constData()),"F32");
        const double inp=decode(reinterpret_cast<const uchar*>(iscale.constData()),"F32");
        require(std::isfinite(global)&&global>0&&std::isfinite(inp)&&inp>0,"Invalid FP4/NVFP4 scalar scale");
        out.inputScale=float(inp);
        const U64 groupsPerRow=cols/16;
        for(U64 r=0;r<rows;++r){
            if((r&255)==0)report(pg,"Decoding "+proj+" ("+srcPrecision+")",r,rows);
            for(U64 g=0;g<groupsPerRow;++g){
                const int sc=uchar(bscale[int(r*groupsPerRow+g)]);
                const double eff=decodePositiveE4M3(sc)*global;
                for(U64 j=0;j<16;++j){
                    const U64 c=g*16+j;
                    const int byte=uchar(packed[int(r*(cols/2)+c/2)]);
                    const int nib=(c&1)?(byte>>4):(byte&15);
                    const double v=decodeE2M1(nib)*eff;
                    require(std::isfinite(v),"Non-finite decoded FP4 weight");
                    out.values[int(r*cols+c)]=v;
                }
            }
        }
        return out;
    }
    if(srcPrecision=="MXFP4"){
        require(cols%32==0,"MXFP4 columns must be divisible by 32");
        const QByteArray packed=readChecked(proj+".weight","U8");
        const QByteArray bscale=readChecked(proj+".weight_scale","U8");
        require(U64(packed.size())==rows*(cols/2)&&U64(bscale.size())==rows*(cols/32),"MXFP4 chunk size mismatch");
        const U64 groupsPerRow=cols/32;
        for(U64 r=0;r<rows;++r){
            if((r&255)==0)report(pg,"Decoding "+proj+" (MXFP4)",r,rows);
            for(U64 g=0;g<groupsPerRow;++g){
                const int exp=uchar(bscale[int(r*groupsPerRow+g)]);
                require(exp!=255,"Reserved/NaN MXFP4 E8M0 scale encountered");
                const double factor=std::ldexp(1.0,exp-127);
                for(U64 j=0;j<32;++j){
                    const U64 c=g*32+j;
                    const int byte=uchar(packed[int(r*(cols/2)+c/2)]);
                    const int nib=(c&1)?(byte>>4):(byte&15);
                    const double v=decodeE2M1(nib)*factor;
                    require(std::isfinite(v),"Non-finite decoded MXFP4 weight");
                    out.values[int(r*cols+c)]=v;
                }
            }
        }
        return out;
    }
    throw Error("Unsupported source precision for quantized transfer: "+srcPrecision);
}
EncodedProjection encodeTargetProjection(const DecodedProjection&src,const QString&proj,const QString&dstPrecision,const Progress&pg){
    EncodedProjection out;
    const U64 rows=src.rows,cols=src.cols,total=rows*cols;
    report(pg,"Encoding "+proj+" ("+dstPrecision+")",0,rows);
    if(dstPrecision=="F32"||dstPrecision=="F16"||dstPrecision=="BF16"){
        const int unit=safeType(dstPrecision).unit;
        QByteArray buf(int(total*U64(unit)),Qt::Uninitialized);
        auto*w=reinterpret_cast<uchar*>(buf.data());
        for(U64 i=0;i<total;++i){
            const double x=src.values[int(i)];
            const float f=float(x);quint32 bits;std::memcpy(&bits,&f,sizeof bits);
            if(dstPrecision=="F32")qToLittleEndian<quint32>(bits,w+i*unit);
            else qToLittleEndian<quint16>(dstPrecision=="BF16"?bfloatWord(bits):halfWord(bits),w+i*unit);
            const double y=decode(w+i*unit,dstPrecision);
            if(!std::isfinite(y)){out.overflow=true;return out;}
            const double err=std::abs(y-x);out.maxError=qMax(out.maxError,err);
            if(err!=0)++out.rounded;
        }
        out.roleBytes[proj+".weight"]=buf;
        out.roleHashes[proj+".weight"]=digest(buf);
        return out;
    }
    if(dstPrecision=="MXFP4"){
        require(cols%32==0,"MXFP4 target columns must be divisible by 32");
        const U64 groupsPerRow=cols/32;
        QByteArray packed(int(rows*(cols/2)),'\0');
        QByteArray scales(int(rows*groupsPerRow),'\0');
        for(U64 r=0;r<rows;++r){
            if((r&255)==0)report(pg,"Encoding "+proj+" (MXFP4)",r,rows);
            for(U64 g=0;g<groupsPerRow;++g){
                double maxAbs=0;
                for(U64 j=0;j<32;++j)maxAbs=qMax(maxAbs,std::abs(src.values[int(r*cols+g*32+j)]));
                int exp=127;
                if(maxAbs>0){
                    const double needed=std::ceil(std::log2(maxAbs/6.0))+127.0;
                    if(!std::isfinite(needed)||needed>254.0){out.overflow=true;return out;}
                    exp=qBound(0,int(needed),254);
                }
                const double scale=std::ldexp(1.0,exp-127);
                scales[int(r*groupsPerRow+g)]=char(uchar(exp));
                for(U64 j=0;j<32;++j){
                    const U64 c=g*32+j;
                    const double x=src.values[int(r*cols+c)];
                    const int code=encodeE2M1(x/scale);
                    const U64 byteIdx=r*(cols/2)+c/2;
                    uchar b=uchar(packed[int(byteIdx)]);
                    if(c&1)b=uchar((b&0x0f)|(code<<4));else b=uchar((b&0xf0)|(code&0x0f));
                    packed[int(byteIdx)]=char(b);
                    const double y=decodeE2M1(code)*scale;
                    if(!std::isfinite(y)){out.overflow=true;return out;}
                    const double err=std::abs(y-x);out.maxError=qMax(out.maxError,err);
                    if(err!=0)++out.rounded;
                }
            }
        }
        out.roleBytes[proj+".weight"]=packed;out.roleHashes[proj+".weight"]=digest(packed);
        out.roleBytes[proj+".weight_scale"]=scales;out.roleHashes[proj+".weight_scale"]=digest(scales);
        return out;
    }
    if(isFp4Precision(dstPrecision)){
        require(cols%16==0,"FP4/NVFP4 target columns must be divisible by 16");
        const U64 groupsPerRow=cols/16;
        double globalMax=0;
        for(double v:src.values)globalMax=qMax(globalMax,std::abs(v));
        const double rawGlobal=globalMax>0?(globalMax/(6.0*448.0)):1.0;
        const float globalScale=float(qMax(rawGlobal,1e-12));
        if(!std::isfinite(globalScale)||globalScale<=0){out.overflow=true;return out;}
        const float inputScale=(std::isfinite(src.inputScale)&&src.inputScale>0)?src.inputScale:1.0f;
        QByteArray packed(int(rows*(cols/2)),'\0');
        QByteArray scales(int(rows*groupsPerRow),'\0');
        for(U64 r=0;r<rows;++r){
            if((r&255)==0)report(pg,"Encoding "+proj+" ("+dstPrecision+")",r,rows);
            for(U64 g=0;g<groupsPerRow;++g){
                double blockMax=0;
                for(U64 j=0;j<16;++j)blockMax=qMax(blockMax,std::abs(src.values[int(r*cols+g*16+j)]));
                const double neededMicro=blockMax>0?(blockMax/(6.0*double(globalScale))):0.0;
                const int code=encodePositiveE4M3(neededMicro);
                const double eff=decodePositiveE4M3(code)*double(globalScale);
                scales[int(r*groupsPerRow+g)]=char(uchar(code));
                for(U64 j=0;j<16;++j){
                    const U64 c=g*16+j;
                    const double x=src.values[int(r*cols+c)];
                    const int nib=encodeE2M1(x/eff);
                    const U64 byteIdx=r*(cols/2)+c/2;
                    uchar b=uchar(packed[int(byteIdx)]);
                    if(c&1)b=uchar((b&0x0f)|(nib<<4));else b=uchar((b&0xf0)|(nib&0x0f));
                    packed[int(byteIdx)]=char(b);
                    const double y=decodeE2M1(nib)*eff;
                    if(!std::isfinite(y)){out.overflow=true;return out;}
                    const double err=std::abs(y-x);out.maxError=qMax(out.maxError,err);
                    if(err!=0)++out.rounded;
                }
            }
        }
        auto f32Bytes=[](float v){
            QByteArray b(4,'\0');quint32 u;std::memcpy(&u,&v,4);
            qToLittleEndian<quint32>(u,reinterpret_cast<uchar*>(b.data()));return b;
        };
        const QByteArray gBytes=f32Bytes(globalScale),iBytes=f32Bytes(inputScale);
        out.roleBytes[proj+".weight"]=packed;out.roleHashes[proj+".weight"]=digest(packed);
        out.roleBytes[proj+".weight_scale"]=scales;out.roleHashes[proj+".weight_scale"]=digest(scales);
        out.roleBytes[proj+".weight_scale_2"]=gBytes;out.roleHashes[proj+".weight_scale_2"]=digest(gBytes);
        out.roleBytes[proj+".input_scale"]=iBytes;out.roleHashes[proj+".input_scale"]=digest(iBytes);
        return out;
    }
    throw Error("Unsupported target precision for quantized transfer: "+dstPrecision);
}
}
