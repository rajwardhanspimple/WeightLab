// Exercise the same dispatch routine used by the real solver against a deliberately
// arm/position-dependent direct traversal, not a speed measurement or a model claim.
void verifyForwardScheduling(){
    const QVector<TokenArm> arms{TokenArm::Original,TokenArm::Identity,TokenArm::Sibling,TokenArm::Instruct};
    int checked=0;
    for(int l=0;l<24;l++){
        QVector<QVector<ForwardUse>> uses(34);
        int expected[4][4][8]{},observed[4][4][8]{};
        for(int a=0;a<4;a++){
            QVector<QVector<int>> ids;for(int t=0;t<4;t++){
                QVector<int> row;for(int k=0;k<8;k++){int slot=(t*8+k+a*5+l*7)%32;row<<slot;
                    int source=slot;if(l==0&&slot==0)source=a==1?33:a==2?1:a==3?32:0;
                    expected[a][t][k]=1+source;
                }ids<<row;
            }scheduleForwardUses(uses,arms[a],a,l,ids);
        }
        for(int src=0;src<uses.size();src++)for(const auto&use:uses[src]){
            int &out=observed[use.a][use.t][use.k];assertTest(!out,"scheduled use must not be overwritten");out=src+1;
        }
        for(int a=0;a<4;a++)for(int t=0;t<4;t++)for(int k=0;k<8;k++){assertTest(observed[a][t][k]==expected[a][t][k],"each independently routed slot uses its own condition/layer source");++checked;}
    }
    assertTest(checked==3072,"complete 24-layer dispatch controls");
    for(const auto&invalid:QVector<QVector<int>>{{0,1,2,3,4,5,6,6},{0,1,2,3,4,5,6,32},{0,1}}){
        bool caught=false;try{QVector<QVector<ForwardUse>> slotsBySource(34);scheduleForwardUses(slotsBySource,arms[0],0,0,{invalid});}catch(const Error&){caught=true;}assertTest(caught,"invalid internal schedule rejected");
    }
}
