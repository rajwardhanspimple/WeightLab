#pragma once
#include "core.hpp"
#include <QtWidgets/QDialog>
class QCheckBox;
namespace wl {
class TransferReview final : public QDialog {
public:
    explicit TransferReview(const TransferPlan&,const QString&archiveName,const QString&targetName,QWidget*parent=nullptr);
    bool copyUntouchedShards()const;
private:
    QCheckBox* copyUntouchedBox_=nullptr;
};
}
