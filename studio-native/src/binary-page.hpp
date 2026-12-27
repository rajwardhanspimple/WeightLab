#pragma once
#include "core.hpp"
#include <QtCore/QtEndian>

namespace wl {
// One small, tensor-relative edit. Never permit an offset into the header,
// an adjacent tensor, a pinned source shard or a verified expert archive.
struct BinaryPage {
    int index=-1;
    U64 start=0;
    QByteArray before,after;
    QString destination;
};

inline bool binaryWritable(const Model&m,const Tensor&t){
    return m.editableCheckpoint() && m.shards.isEmpty() && t.blockElements==1 &&
        (t.dtype=="F32" || t.dtype=="F16" || t.dtype=="BF16");
}
inline void checkBinaryFile(const Model&m,const QFile&f){
    require(!m.stale && U64(f.size())==m.fileBytes &&
        f.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()==m.modifiedMs,
        "Source changed. Reopen the checkpoint.");
}
inline QByteArray binaryPageBytes(const Model&m,int index,U64 start){
    require(index>=0 && index<m.tensors.size() && m.format=="SafeTensors" &&
        m.shards.isEmpty() && !m.expertInterchange,"Select a single SafeTensors checkpoint.");
    const auto&t=m.tensors[index];
    require(t.offset>=m.headerBytes && t.offset<=m.fileBytes && t.bytes<=m.fileBytes-t.offset &&
        start<t.bytes && start%8==0,"Invalid tensor page.");
    QFile file(m.path);
    require(file.open(QIODevice::ReadOnly),"Cannot read source.");
    checkBinaryFile(m,file);
    const auto count=qint64(qMin<U64>(8,t.bytes-start));
    require(file.seek(qint64(t.offset+start)),"Cannot seek to this tensor.");
    const auto bytes=file.read(count);
    require(bytes.size()==count,"Incomplete tensor page.");
    checkBinaryFile(m,file);
    return bytes;
}
inline void exportBinaryPage(const Model&m,const BinaryPage&page,const Progress&progress){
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
    QCryptographicHash header(QCryptographicHash::Sha256),expected(QCryptographicHash::Sha256);
    for(U64 pos=0;pos<m.fileBytes;){
        require(!progress||progress("Writing edited copy",pos,m.fileBytes),"Cancelled");
        const auto count=int(qMin<U64>(4*1024*1024,m.fileBytes-pos));
        QByteArray data=source.read(count);
        require(data.size()==count,"Incomplete source read.");
        if(pos<m.headerBytes)header.addData(data.constData(),int(qMin<U64>(count,m.headerBytes-pos)));
        for(int i=0;i<page.after.size();++i){
            const U64 address=offset+U64(i);
            if(address<pos || address>=pos+U64(count))continue;
            const int local=int(address-pos);
            require(data.at(local)==page.before.at(i),"Source changed during copy.");
            data[local]=page.after.at(i);
        }
        expected.addData(data);
        require(staged.write(data)==count,"Cannot write copy. Check free disk space.");
        pos+=U64(count);
    }
    checkBinaryFile(m,source);
    require(QString::fromLatin1(header.result().toHex())==m.headerHash,"Source header changed.");
    require(staged.flush() && staged.seek(0),"Cannot read back the staged copy.");
    QCryptographicHash actual(QCryptographicHash::Sha256);
    for(U64 pos=0;pos<m.fileBytes;){
        require(!progress||progress("Verifying copy",pos,m.fileBytes),"Cancelled");
        const int count=int(qMin<U64>(4*1024*1024,m.fileBytes-pos));
        const auto data=staged.read(count);
        require(data.size()==count,"Incomplete copy.");
        actual.addData(data);
        pos+=U64(count);
    }
    require(actual.result()==expected.result() && U64(staged.size())==m.fileBytes,"Copy verification failed.");
    require(staged.rename(page.destination),"Cannot publish this copy. Choose a new path.");
    staged.setAutoRemove(false);
}
}
