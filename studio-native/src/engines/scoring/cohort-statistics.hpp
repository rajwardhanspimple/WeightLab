#pragma once
#include "../../core.hpp"
#include <algorithm>
#include <cmath>
namespace wl {
struct ForeignCohortStats{QJsonObject even,odd;};
inline ForeignCohortStats pairedArticleStats(const QVector<double>&even,const QVector<double>&odd){
    require(even.size()==24&&odd.size()==24,"Exactly 24 independent source articles required");const int N=24,B=20000;double sums[2]{0,0};QVector<double> samples[2];for(int k=0;k<2;k++)samples[k].reserve(B);
    for(int i=0;i<N;i++){require(std::isfinite(even[i])&&std::isfinite(odd[i]),"Nonfinite article NLL difference");sums[0]+=even[i];sums[1]+=odd[i];}
    quint32 state=20261223;const quint64 nonzeroStates=(quint64(1)<<32)-1,limit=nonzeroStates-nonzeroStates%N;auto idx=[&](){quint32 x;do{state^=state<<13;state^=state>>17;state^=state<<5;x=state;}while(quint64(x)>limit);return int(x%N);};
    for(int b=0;b<B;b++){double e=0,o=0;for(int j=0;j<N;j++){int id=idx();e+=even[id];o+=odd[id];}samples[0]<<e/N;samples[1]<<o/N;}
    QJsonObject result[2];for(int k=0;k<2;k++){std::sort(samples[k].begin(),samples[k].end());auto q=[&](double p){double v=p*(B-1);int lo=int(v);return samples[k][lo]+(v-lo)*(samples[k][qMin(lo+1,B-1)]-samples[k][lo]);};result[k]={{"meanDeltaNLL",sums[k]/N},{"pairedArticlePercentile95",QJsonArray{q(.025),q(.975)}}};}
    return {result[0],result[1]};
}
}
