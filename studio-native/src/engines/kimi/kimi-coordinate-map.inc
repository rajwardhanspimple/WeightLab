QVector<int> declaredCoordinates(int original,int selected,bool spread){
    require(selected>0&&selected<=original,"Coordinate budget outside source geometry");QVector<int> result;result.reserve(selected);for(int j=0;j<selected;++j)result<<int(spread?U64(j)*U64(original)/U64(selected):U64(j));return result;
}
QJsonObject declaredMapReceipt(const QVector<int>&v){QByteArray raw;QJsonArray ids;for(int i:v){char b[4];qToLittleEndian<quint32>(quint32(i),reinterpret_cast<uchar*>(b));raw.append(b,4);ids<<i;}return{{"indices",ids},{"u32leSHA256",digest(raw)}};}
