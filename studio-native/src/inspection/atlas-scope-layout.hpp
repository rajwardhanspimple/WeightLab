#pragma once
#include "../core.hpp"
#include "exploded-layout.hpp"
namespace wl {
// Physical families exist only where names explicitly scoped encoder or decoder
// records. Other models retain the original compact atlas. No graph inference.
struct ScopeDeckRow{QVector<int> keys;QMap<QString,U64> roleBytes;int deck=0,index=0;};
struct ScopeDeck{QString title,compact;QVector<int> keys;QVector<int> rows;float origin=0,width=0;int localRows=1;ExplodedLayout exploded{1,1,58,1};};
class ScopeDeckLayout{
    bool separated_=false,exploded_=false;int lanes_=1;
public:
    QVector<ScopeDeck> decks;QVector<ScopeDeckRow> groups;
    ScopeDeckLayout(const Model&m,bool exploded,int separation,float aspect,bool overview=true):separated_(overview&&!m.scopedLabels.isEmpty()),exploded_(exploded),lanes_(qMax(1,m.roleCounts.size())){
        if(!overview)return;
        const auto keys=m.layers.keys();const int step=qMax(1,qCeil(double(keys.size())/128.));
        if(!separated_){ScopeDeck d;d.keys=keys.toVector();decks<<d;}
        else{
            ScopeDeck fields[4];fields[0].title="Encoder";fields[0].compact="ENC";fields[1].title="Decoder";fields[1].compact="DEC";fields[2].title="Language";fields[2].compact="LANG";fields[3].title="Non-layer / other";fields[3].compact="OTHER";
            for(int k:keys){const auto&ids=m.layers[k];if(ids.isEmpty())continue;const auto&t=m.tensors[ids.first()];int family=t.scope=="Encoder block"?0:t.scope=="Decoder block"?1:k>=0?2:3;fields[family].keys<<k;}
            for(auto&d:fields)if(!d.keys.isEmpty())decks<<d;
        }
        for(int d=0;d<decks.size();++d){auto&deck=decks[d];for(int i=0;i<deck.keys.size();i+=step){ScopeDeckRow g;g.deck=d;g.index=deck.rows.size();for(int j=i;j<qMin(i+step,deck.keys.size());++j){const auto key=deck.keys[j];g.keys<<key;const auto&stats=m.layerStats[key];for(auto role=stats.roleBytes.cbegin();role!=stats.roleBytes.cend();++role)g.roleBytes[role.key()]+=role.value();}deck.rows<<groups.size();groups<<g;}
            deck.exploded=ExplodedLayout(deck.rows.size(),lanes_,separation,separated_?aspect/qMax(1,decks.size()):aspect);
            deck.localRows=exploded_?deck.exploded.rows:deck.rows.size();
            deck.width=exploded_?(deck.exploded.banks-1)*deck.exploded.bankPitch+(lanes_-1)*deck.exploded.xPitch+2.4f:(lanes_-1)*1.1f+2.4f;
        }
        if(separated_){float total=0;for(const auto&d:decks)total+=d.width;total+=qMax(0,decks.size()-1)*2.8f;float cursor=-total*.5f;for(auto&d:decks){d.origin=cursor+d.width*.5f;cursor+=d.width+2.8f;}}
    }
    bool separated()const{return separated_;}
    int lanes()const{return lanes_;}
    int bankCount()const{int n=0;for(const auto&d:decks)n+=exploded_?d.exploded.banks:1;return n;}
    QVector3D location(int group,int lane)const{
        const auto&row=groups[group];const auto&d=decks[row.deck];
        QVector3D p=exploded_?d.exploded.location(row.index,lane):QVector3D((lane-(lanes_-1)*.5f)*1.1f,(row.index-(d.rows.size()-1)*.5f)*.48f+.125f,0);
        p.setX(p.x()+d.origin);return p;
    }
    float floorY()const{float min=0;for(const auto&d:decks)min=qMin(min,exploded_?-(d.localRows-1)*.5f*d.exploded.yPitch-.46f:-d.rows.size()*.48f*.5f-.28f);return min;}
    float halfExtent()const{float e=8.;for(const auto&d:decks)e=qMax(e,std::abs(d.origin)+d.width*.5f);return e;}
    bool selected(int group,int key)const{return groups[group].keys.contains(key);}
};
}
