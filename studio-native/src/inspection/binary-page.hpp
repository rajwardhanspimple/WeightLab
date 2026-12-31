#pragma once
#include "../core.hpp"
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
void exportBinaryPage(const Model&m,const BinaryPage&page,const Progress&progress={});
}
