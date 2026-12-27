#pragma once
#include "core.hpp"
#include <QMap>
namespace wl {
struct IoMetrics {
    U64 readBytes = 0;
    U64 writeBytes = 0;
    U64 sha256Bytes = 0;
    QMap<QString, U64> readByFile;
};
void setIoMetrics(IoMetrics* sink);
IoMetrics* currentIoMetrics();
}
