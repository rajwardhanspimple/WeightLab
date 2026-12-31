// Small bundled tests assert fail-closed paths without impersonating the pinned index.
void verifyKimiGuards(const QString&tmp){
    CatalogData unrelated;unrelated.indexHash=QString(64,'0');KimiMetadata absent;
    bool wrongIndex=false,canceledMeta=false,unknown=false,wrongRef=false,partial=false;
    try{(void)readKimiMetadata(unrelated,"missing","missing");}catch(const Error&e){wrongIndex=QString::fromUtf8(e.what()).contains("exact pinned");}
    try{(void)readKimiMetadata(unrelated,"missing","missing",[](const QString&,U64,U64){return false;});}catch(const Error&e){canceledMeta=QString::fromUtf8(e.what())=="Cancelled";}
    try{(void)kimiExpertPreflight(unrelated,absent,0,0);}catch(const Error&){unknown=true;}
    auto nonExpert=QDir(tmp).filePath("not-kimi-reference.moex");putNew(nonExpert,"ordinary local bytes, not an expert archive");
    try{(void)readKimiReference(nonExpert);}catch(const Error&){wrongRef=true;}
    auto partialExpert=QDir(tmp).filePath("incomplete-reference.moex");putNew(partialExpert,QByteArray("MOEX\x02\0\0\0",8));
    try{(void)readKimiReference(partialExpert);}catch(const Error&){partial=true;}
    assertTest(wrongIndex&&canceledMeta&&unknown&&wrongRef&&partial,"Kimi metadata preflight must refuse unrelated sources, respect cancellation, and reject missing metadata or invalid .moex references");
}
