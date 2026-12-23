// Small bundled tests assert fail-closed paths without impersonating the pinned index.
void verifyKimiGuards(const QString&tmp){
    CatalogData unrelated;unrelated.indexHash=QString(64,'0');KimiMetadata absent;
    bool wrongIndex=false,unknown=false,wrongRef=false,partial=false;
    try{(void)readKimiMetadata(unrelated,"missing","missing");}catch(const Error&e){wrongIndex=QString::fromUtf8(e.what()).contains("exact pinned");}
    try{(void)kimiExpertPreflight(unrelated,absent,0,0);}catch(const Error&){unknown=true;}
    auto nonExpert=QDir(tmp).filePath("not-kimi-reference.moex");putNew(nonExpert,"ordinary local bytes, not an expert archive");
    try{(void)readKimiReference(nonExpert);}catch(const Error&){wrongRef=true;}
    auto partialExpert=QDir(tmp).filePath("incomplete-reference.moex");putNew(partialExpert,QByteArray("MOEX\x02\0\0\0",8));
    try{(void)readKimiReference(partialExpert);}catch(const Error&){partial=true;}
    assertTest(wrongIndex&&unknown&&wrongRef&&partial,"Kimi metadata preflight must refuse unrelated sources, missing metadata and invalid .moex references");
}
