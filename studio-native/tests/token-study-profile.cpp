// Optional local read-only QA. Only a digest of the full result leaves the process.
// External wall time / peak RSS are measured by the host, not by the application.
#include "core.hpp"
#include <iostream>
using namespace wl;
int main(int argc,char**argv){
    QCoreApplication app(argc,argv);auto a=app.arguments();bool cancel=a.size()==5&&a.last()=="--cancel-identity";
    if(a.size()!=4&&!cancel)return 2;
    QElapsedTimer timer;timer.start();int loads=0,identityOps=0;U64 bytes=0;QMap<QString,int> counts;
    try {
        auto r=contrastGraniteTokens(a[1],a[2],parseReplayTokens(a[3]),true,[&](const QString&msg,U64 done,U64 total){
            int p=msg.indexOf("Checking model.");if(p>=0&&!done){++loads;bytes+=total;counts[msg.mid(p+9)]++;}
            if(msg.startsWith("Identity · layer 1 · Causal grouped-query attention")){++identityOps;if(cancel)return false;}
            return true;
        });
        if(cancel)return 3;
        auto raw=QJsonDocument(r).toJson(QJsonDocument::Compact);
        QJsonObject summary{{"elapsedMilliseconds",double(timer.elapsed())},{"verifiedTensorMaterializations",loads},
            {"distinctOriginalTensors",counts.size()},{"cumulativeVerifiedTensorBytes",QString::number(bytes)},
            {"fullPrivateResultSHA256",QString::fromLatin1(QCryptographicHash::hash(raw,QCryptographicHash::Sha256).toHex())},
            {"scope","One local run, including fresh full source verification and four condition evaluations; not universal benchmark data."}};
        std::cout<<QJsonDocument(summary).toJson().toStdString();return 0;
    }catch(const Error&e){
        if(cancel&&identityOps&&QString::fromUtf8(e.what()).contains("Cancel",Qt::CaseInsensitive)){std::cout<<"Stopped during independently recomputed identity attention on layer 1; no result produced.\n";return 0;}
        std::cerr<<e.what()<<"\n";return 1;
    }
}
