#pragma once
#include "core.hpp"
#include <QtWidgets/QDialog>
namespace wl {
class TransferReview final : public QDialog {
public:
    explicit TransferReview(const TransferPlan&,const QString&archiveName,const QString&targetName,QWidget*parent=nullptr);
};
}
