#pragma once
#include "../../core.hpp"
#include <algorithm>
#include <cmath>
namespace wl {
struct LocalRoutedBank {int h=0,f=0,e=0,k=0,target=0,sibling=1;QVector<float> router,input,down,otherInput,otherDown;};
inline QJsonArray localRoutedContrast(const LocalRoutedBank&b,const QStringList&labels,const QVector<QVector<double>>&vectors,const Progress&progress={}){
    const int H=b.h,F=b.f,E=b.e,K=b.k,S=b.target,B=b.sibling;const qint64 plane=qint64(H)*F;
    require(H>0&&F>0&&H<=4096&&F<=4096&&E>=2&&E<=128&&K>=1&&K<=E&&S>=0&&S<E&&B>=0&&B<E&&plane*E<=33554432&&b.input.size()==plane*E*2&&b.down.size()==plane*E&&b.router.size()==H*E&&b.otherInput.size()==plane*2&&b.otherDown.size()==plane,"Invalid routed diagnostic bank geometry");
    require(!vectors.isEmpty()&&vectors.size()<=8&&labels.size()==vectors.size(),"Routed probes require one to eight explicitly labeled vectors");
    auto values=[](const QVector<double>&x){QJsonArray a;for(double y:x){require(std::isfinite(y),"Routed response is not finite");a.append(y);}return a;};
    auto expert=[&](const float*in,const float*out,const QVector<double>&x){QVector<double> mixed(F),y(H);for(int i=0;i<F;++i){double a=0,u=0;const float*g=in+i*H,*up=in+(F+i)*H;for(int j=0;j<H;++j){a+=g[j]*x[j];u+=up[j]*x[j];}const double z=std::exp(-std::abs(a));mixed[i]=(a>=0?a/(1+z):a*z/(1+z))*u;}for(int j=0;j<H;++j){double sum=0;const float*row=out+j*F;for(int i=0;i<F;++i)sum+=row[i]*mixed[i];y[j]=sum;}return y;};
    auto delta=[](const QVector<double>&a,const QVector<double>&baseline){double ss=0,peak=0;for(int j=0;j<a.size();++j){double d=a[j]-baseline[j];ss+=d*d;peak=qMax(peak,std::abs(d));}require(std::isfinite(ss),"Non-finite diagnostic difference");return QJsonObject{{"rms",std::sqrt(ss/a.size())},{"maxAbs",peak}};};
    QJsonArray all;
    for(int v=0;v<vectors.size();++v){const auto&x=vectors[v];require(x.size()==H,"Wrong local probe width");for(double n:x)require(std::isfinite(n)&&std::abs(n)<=1e6,"Diagnostic vector outside bounded range");
        QVector<double> score(E);QVector<int> order;for(int e=0;e<E;++e){order<<e;double s=0;const float*r=b.router.constData()+e*H;for(int j=0;j<H;++j)s+=r[j]*x[j];require(std::isfinite(s),"Router score is not finite");score[e]=s;}
        std::sort(order.begin(),order.end(),[&](int i,int j){return score[i]==score[j]?i<j:score[i]>score[j];});double sum=0;for(int j=0;j<K;++j)sum+=std::exp(score[order[j]]-score[order[0]]);
        QJsonArray routes;QVector<double> base(H),same(H),other(H);double routeWeight=0;bool selected=false;
        for(int j=0;j<K;++j){if(progress&&!progress("Evaluating selected experts · "+labels[v],v*K+j,vectors.size()*K))throw Error("Cancelled");const int id=order[j];double weight=std::exp(score[id]-score[order[0]])/sum;routes.append(QJsonObject{{"slot",id},{"score",score[id]},{"weight",weight}});
            const auto y=expert(b.input.constData()+id*2*plane,b.down.constData()+id*plane,x);QVector<double> sameY,otherY;
            if(id==S){selected=true;routeWeight=weight;sameY=expert(b.input.constData()+B*2*plane,b.down.constData()+B*plane,x);otherY=expert(b.otherInput.constData(),b.otherDown.constData(),x);}
            for(int a=0;a<H;++a){base[a]+=weight*y[a];same[a]+=weight*(id==S?sameY[a]:y[a]);other[a]+=weight*(id==S?otherY[a]:y[a]);}}
        all.append(QJsonObject{{"label",labels[v]},{"topK",routes},{"boundaryTie",K<E&&score[order[K-1]]==score[order[K]]},{"targetSelected",selected},{"targetWeight",routeWeight},{"base",values(base)},{"sameModel",values(same)},{"instruct",values(other)},{"sameModelMinusBase",delta(same,base)},{"instructMinusBase",delta(other,base)}});
    }return all;
}
}
