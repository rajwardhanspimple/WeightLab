#pragma once
#include "../../core.hpp"
#include <algorithm>
namespace wl {
struct FixedRank {QVector<int> ids;QVector<double> weights;};
inline FixedRank rankFixedRouter(const QVector<double>&scores,int k){
    require(k>=1&&k<=scores.size(),"Invalid fixed router rank count");
    QVector<int> ids;for(int i=0;i<scores.size();++i){require(std::isfinite(scores[i]),"Nonfinite router score");ids<<i;}
    std::sort(ids.begin(),ids.end(),[&](int a,int b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];});ids.resize(k);
    FixedRank out;out.ids=ids;double den=0;for(int id:ids){double w=std::exp(scores[id]-scores[ids[0]]);out.weights<<w;den+=w;}for(auto&w:out.weights)w/=den;return out;
}
inline double checkedRouterBias(const QString&text){
    bool ok=false;double bias=QLocale::c().toDouble(text.trimmed(),&ok);require(ok&&std::isfinite(bias)&&std::abs(bias)<=8,"Use a finite fixed router score offset between -8 and +8 inclusive");return bias;
}
inline QJsonObject fixedBiasEvidence(const QVector<double>&base,double bias,FixedRank&after){
    require(base.size()==32&&std::isfinite(bias)&&std::abs(bias)<=8,"Unsupported fixed-score intervention");
    auto before=rankFixedRouter(base,8);QVector<double>adjusted=base;if(bias!=0.)adjusted[0]+=bias;after=rankFixedRouter(adjusted,8);
    QVector<int>rivals;for(int i=1;i<base.size();i++)rivals<<i;std::sort(rivals.begin(),rivals.end(),[&](int a,int b){return base[a]==base[b]?a<b:base[a]>base[b];});const int cutoffId=rivals[7];
    int b=before.ids.indexOf(0),a=after.ids.indexOf(0);QJsonArray oldIds,newIds,oldW,newW;for(int i=0;i<8;i++){oldIds<<before.ids[i];newIds<<after.ids[i];oldW<<before.weights[i];newW<<after.weights[i];}
    return {{"slot",0},{"naturalScore",base[0]},{"adjustedScore",adjusted[0]},{"fixedOffset",bias},{"eighthRivalSlot",cutoffId},{"eighthRivalScore",base[cutoffId]},
        {"offsetToTieEighthRival",base[cutoffId]-base[0]},{"naturalRank",b<0?QJsonValue(QJsonValue::Null):QJsonValue(b+1)},{"adjustedRank",a<0?QJsonValue(QJsonValue::Null):QJsonValue(a+1)},
        {"naturalEffectiveWeight",b<0?0:before.weights[b]},{"adjustedEffectiveWeight",a<0?0:after.weights[a]},
        {"naturalTop8",oldIds},{"adjustedTop8",newIds},{"naturalWeights",oldW},{"adjustedWeights",newW},{"membershipChanged",(a<0)!=(b<0)},
        {"mixtureChanged",before.ids!=after.ids||before.weights!=after.weights}};
}
}
