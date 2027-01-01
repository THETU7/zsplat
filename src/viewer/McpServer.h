#pragma once

#include <functional>
#include <QJsonArray>
#include <QJsonObject>
#include <QTcpServer>
#include <vector>

namespace zsplat::viewer {

using ToolReply = std::function<void(QJsonObject, QJsonArray)>;
using ToolHandler = std::function<void(const QJsonObject&, ToolReply)>;

struct ToolParameter {
    QString name;
    QString type;
    QString description;
    bool required = true;
    // Lower bound for integers or minimum trimmed length for strings.
    int minimum = 1;
    // Array parameters contain exactly this many finite numbers.
    int length = 0;
};

class McpServer final : public QTcpServer {
public:
    void add_tool(QString name,
                  QString description,
                  std::vector<ToolParameter> parameters,
                  ToolHandler handler);
    bool start(quint16 port);

    static void tool_error(const ToolReply& reply,
                           const QString& code,
                           const QString& message);

private:
    void accept_connections();
    void dispatch(QTcpSocket& socket, const QByteArray& body);

    struct Tool {
        QJsonObject definition;
        std::vector<ToolParameter> parameters;
        ToolHandler handler;
    };
    std::vector<Tool> tools_;
};

}  // namespace zsplat::viewer
