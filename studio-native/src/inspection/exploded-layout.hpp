#pragma once
#include <QtCore/QtMath>
#include <QtGui/QVector3D>
namespace wl {
// A spatial index of real layer groups, not additional model nodes or graph edges.
// Progressive numbering flows from the top down, then to the next bank.
struct ExplodedLayout {
    int rows=1,banks=1,lanes=1;float xPitch=1.7f,yPitch=1.f,bankPitch=4.f,amount=.58f;
    ExplodedLayout(int groups,int roleLanes,int separation,float viewAspect){
        groups=qMax(1,groups);lanes=qMax(1,roleLanes);amount=qBound(0,separation,100)/100.f;
        xPitch=1.58f+amount*1.48f;yPitch=.70f+amount*1.27f;
        bankPitch=(lanes-1)*xPitch+3.4f+amount*1.8f;
        // Choose banks once from the available aspect ratio, not from the slider,
        // so adjusting separation never unexpectedly reorders a layer.
        float target=qBound(.85f,viewAspect,2.25f);
        rows=qBound(1,qCeil(std::sqrt(float(groups)*(2.4f*lanes+2.8f)/(1.42f*target))),groups);
        banks=(groups+rows-1)/rows;
    }
    QVector3D location(int group,int lane)const{
        const int bank=group/rows,r=group%rows;
        return QVector3D((bank-(banks-1)*.5f)*bankPitch+(lane-(lanes-1)*.5f)*xPitch,
                         ((rows-1)*.5f-r)*yPitch,
                         (lane%2?1.f:-1.f)*(.28f+amount*.55f)+(bank%2?.16f:-.16f));
    }
};
}
