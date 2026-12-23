#pragma once
#include "core.hpp"
namespace wl {
enum class TokenArm { Original, Identity, Sibling, Instruct, InstructBiased };
inline QString armName(TokenArm a) {
    switch(a) {case TokenArm::Original:return "Original";case TokenArm::Identity:return "Identity";case TokenArm::Sibling:return "Sibling";case TokenArm::Instruct:return "Instruct";case TokenArm::InstructBiased:return "Instruct with fixed router offset";}
    throw Error("Unknown token condition");
}
// Slots are local to a layer. Pool IDs 32/33 are internal staging IDs, never routed slots.
inline int storedSource(TokenArm arm,int layer,int slot) {
    if(layer || slot)return slot;
    if(arm==TokenArm::Sibling)return 1;
    if(arm==TokenArm::Instruct||arm==TokenArm::InstructBiased)return 32;
    if(arm==TokenArm::Identity)return 33;
    return slot;
}
struct ForwardUse {int a,t,k;};
inline void scheduleForwardUses(QVector<QVector<ForwardUse>>&uses,TokenArm arm,int a,int layer,const QVector<QVector<int>>&ids) {
    require(uses.size()==34&&a>=0&&a<4&&layer>=0&&layer<24,"Invalid fixed-profile forward schedule");
    for(int t=0;t<ids.size();t++){
        const auto&row=ids[t];require(row.size()==8,"Incomplete top-eight route");quint32 seen=0;
        for(int k=0;k<row.size();k++){
            const int slot=row[k];require(slot>=0&&slot<32,"Invalid routed slot in pinned profile");
            const quint32 bit=quint32(1)<<slot;require(!(seen&bit),"Repeated routed slot in pinned profile");seen|=bit;
            uses[storedSource(arm,layer,slot)]<<ForwardUse{a,t,k};
        }
    }
}
}
