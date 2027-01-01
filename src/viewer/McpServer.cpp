#include "McpServer.h"

#include <algorithm>
#include <cmath>
#include <QHostAddress>
#include <QJsonDocument>
#include <QMap>
#include <QPointer>
#include <QTcpSocket>
#include <QTimer>
#include <stdexcept>

namespace zsplat::viewer {
namespace {

constexpr qsizetype max_headers = 16 * 1024;
constexpr qsizetype max_body = 64 * 1024;
constexpr auto protocol_version = "2025-11-25";

bool supported_version(const QByteArray& version) {
    return version == protocol_version || version == "2025-06-18" ||
           version == "2025-03-26";
}

void respond(QTcpSocket& socket,
             const QByteArray& status,
             const QJsonObject& json = {},
             const QByteArray& extra = {}) {
    if (socket.state() != QAbstractSocket::ConnectedState) return;
    const auto bytes = json.isEmpty()
                           ? QByteArray()
                           : QJsonDocument(json).toJson(QJsonDocument::Compact);
    socket.write(
        "HTTP/1.1 " + status + "\r\nConnection: close\r\n" + extra +
        "Content-Length: " + QByteArray::number(bytes.size()) + "\r\n" +
        (bytes.isEmpty() ? "" : "Content-Type: application/json\r\n") + "\r\n");
    if (!bytes.isEmpty()) socket.write(bytes);
    socket.flush();
    socket.disconnectFromHost();
}

struct HttpRequest {
    QByteArray bytes;
    qsizetype content_start = 0;
    qsizetype content_length = 0;
};

bool read_headers(QTcpSocket& socket, HttpRequest& request, quint16 port) {
    const auto end = request.bytes.indexOf("\r\n\r\n");
    if (end == -1 && request.bytes.size() <= max_headers) return false;
    if (end == -1 || end > max_headers) {
        respond(socket, "431 Request Header Fields Too Large");
        return false;
    }

    const auto lines = request.bytes.left(end).split('\n');
    const auto target = lines.front().trimmed().split(' ');
    if (target.size() != 3 || target[2] != "HTTP/1.1") {
        respond(socket, "400 Bad Request");
        return false;
    }
    QMap<QByteArray, QByteArray> headers;
    for (qsizetype i = 1; i < lines.size(); ++i) {
        const auto split = lines[i].indexOf(':');
        const auto name = lines[i].left(split).toLower();
        if (split < 1 || name != name.trimmed() ||
            (headers.contains(name) &&
             (name == "content-length" || name == "host" || name == "origin" ||
              name == "mcp-protocol-version"))) {
            respond(socket, "400 Bad Request");
            return false;
        }
        headers.insert(name, lines[i].sliced(split + 1).trimmed());
    }
    const auto host = headers.value("host").toLower();
    const auto suffix = ':' + QByteArray::number(port);
    const bool local_host =
        host == "127.0.0.1" + suffix || host == "localhost" + suffix ||
        (port == 80 && (host == "127.0.0.1" || host == "localhost"));
    if (headers.contains("origin") || !local_host) {
        respond(socket, "403 Forbidden");
        return false;
    }
    if (target[1] != "/mcp") {
        respond(socket, "404 Not Found");
        return false;
    }
    if (target[0] != "POST") {
        respond(socket, "405 Method Not Allowed", {}, "Allow: POST\r\n");
        return false;
    }
    if (headers.contains("mcp-protocol-version") &&
        !supported_version(headers.value("mcp-protocol-version"))) {
        respond(socket, "400 Bad Request");
        return false;
    }
    if (headers.value("content-type").split(';').front().trimmed().toLower() !=
        "application/json") {
        respond(socket, "415 Unsupported Media Type");
        return false;
    }
    const auto length = headers.value("content-length");
    bool valid = false;
    const auto count = length.toLongLong(&valid);
    if (!valid || count < 0 || headers.contains("transfer-encoding") ||
        !std::all_of(
            length.begin(),
            length.end(),
            [](char c) { return c >= '0' && c <= '9'; })) {
        respond(socket, "400 Bad Request");
        return false;
    }
    if (count > max_body) {
        respond(socket, "413 Content Too Large");
        return false;
    }
    request.content_start = end + 4;
    request.content_length = static_cast<qsizetype>(count);
    return true;
}

QJsonObject rpc_error(int code, const QString& message, QJsonValue id = {}) {
    return {{"jsonrpc", "2.0"},
            {"id", id},
            {"error", QJsonObject{{"code", code}, {"message", message}}}};
}

QJsonObject rpc_result(const QJsonValue& id, const QJsonObject& result) {
    return {{"jsonrpc", "2.0"}, {"id", id}, {"result", result}};
}

bool valid_argument(const QJsonValue& value, const ToolParameter& parameter) {
    const auto& type = parameter.type;
    if (type == "string")
        return value.isString() &&
               value.toString().trimmed().size() >= parameter.minimum &&
               !value.toString().contains(QChar(u'\0'));
    if (type == "integer")
        return value.isDouble() &&
               value.toInteger(static_cast<qint64>(parameter.minimum) - 1) >=
                   parameter.minimum;
    if (type == "number")
        return value.isDouble() && std::isfinite(value.toDouble());
    if (type == "array") {
        const auto array = value.toArray();
        return value.isArray() && array.size() == parameter.length &&
               std::all_of(
                   array.begin(), array.end(), [](const QJsonValue& item) {
                       return item.isDouble() && std::isfinite(item.toDouble());
                   });
    }
    return type == "boolean" && value.isBool();
}

}  // namespace

bool McpServer::start(quint16 port) {
    connect(this, &QTcpServer::newConnection, this, [this] {
        accept_connections();
    });
    return listen(QHostAddress::LocalHost, port);
}

void McpServer::accept_connections() {
    while (auto* socket = nextPendingConnection()) {
        // Bound idle clients and partially received HTTP messages.
        if (findChildren<QTcpSocket*>(QString(), Qt::FindDirectChildrenOnly)
                .size() > 32) {
            socket->deleteLater();
            continue;
        }
        socket->setReadBufferSize(max_headers + max_body + 4);
        connect(
            socket, &QTcpSocket::disconnected, socket, &QObject::deleteLater);
        QTimer::singleShot(30000, socket, [socket] { socket->abort(); });
        const auto read =
            [this, socket, request = HttpRequest{}, handled = false]() mutable {
                if (handled) return;
                request.bytes += socket->readAll();
                if (!request.content_start &&
                    !read_headers(*socket, request, serverPort()))
                    return;
                if (request.bytes.size() - request.content_start <
                    request.content_length)
                    return;
                handled = true;
                const QPointer<QTcpSocket> client(socket);
                QMetaObject::invokeMethod(
                    this,
                    [this,
                     client,
                     body = request.bytes.mid(request.content_start,
                                              request.content_length)] {
                        if (client &&
                            client->state() == QAbstractSocket::ConnectedState)
                            dispatch(*client, body);
                    },
                    Qt::QueuedConnection);
                request.bytes.clear();
            };
        connect(socket, &QTcpSocket::readyRead, this, read);
        // Qt normally delivers readyRead after newConnection. Also handle
        // bytes already buffered when the connection was accepted.
        if (socket->bytesAvailable())
            QMetaObject::invokeMethod(
                socket, "readyRead", Qt::QueuedConnection);
    }
}

void McpServer::add_tool(QString name,
                         QString description,
                         std::vector<ToolParameter> parameters,
                         ToolHandler handler) {
    QJsonObject properties;
    QJsonArray required;
    for (const auto& parameter : parameters) {
        QJsonObject schema{{"type", parameter.type},
                           {"description", parameter.description}};
        if (parameter.type == "integer") schema["minimum"] = parameter.minimum;
        if (parameter.type == "string") schema["minLength"] = parameter.minimum;
        if (parameter.type == "array") {
            schema["items"] = QJsonObject{{"type", "number"}};
            schema["minItems"] = parameter.length;
            schema["maxItems"] = parameter.length;
        }
        properties[parameter.name] = schema;
        if (parameter.required) required.append(parameter.name);
    }
    const QJsonObject schema{{"type", "object"},
                             {"properties", properties},
                             {"required", required},
                             {"additionalProperties", false}};
    tools_.push_back({{{"name", name},
                       {"description", description},
                       {"inputSchema", schema}},
                      std::move(parameters),
                      std::move(handler)});
}

void McpServer::tool_error(const ToolReply& reply,
                           const QString& code,
                           const QString& message) {
    reply({{"error", QJsonObject{{"code", code}, {"message", message}}}}, {});
}

void McpServer::dispatch(QTcpSocket& socket, const QByteArray& body) {
    QJsonParseError parse_error;
    const auto json = QJsonDocument::fromJson(body, &parse_error);
    if (parse_error.error != QJsonParseError::NoError) {
        respond(socket, "400 Bad Request", rpc_error(-32700, "Parse error"));
        return;
    }
    const auto request = json.object();
    const auto id = request.value("id");
    const auto method = request.value("method").toString();
    const auto raw_params = request.value("params");
    if (request.value("jsonrpc") != "2.0" || method.isEmpty() ||
        !(id.isUndefined() || id.isString() || id.isDouble())) {
        respond(
            socket, "400 Bad Request", rpc_error(-32600, "Invalid request"));
        return;
    }
    if (id.isUndefined()) {
        respond(socket, "202 Accepted");
        return;
    }
    if (!raw_params.isUndefined() && !raw_params.isObject()) {
        respond(
            socket, "200 OK", rpc_error(-32602, "Expected object params", id));
        return;
    }
    const auto params = raw_params.toObject();
    QJsonObject result;
    if (method == "initialize") {
        const auto version = params.value("protocolVersion").toString();
        result = {
            {"protocolVersion",
             supported_version(version.toLatin1())
                 ? QJsonValue(version)
                 : QJsonValue(protocol_version)},
            {"serverInfo",
             QJsonObject{{"name", "zsplat_viewer"}, {"version", "1.0.0"}}},
            {"capabilities", QJsonObject{{"tools", QJsonObject{}}}}};
    } else if (method == "tools/list") {
        QJsonArray listed;
        for (const auto& tool : tools_) listed.append(tool.definition);
        result = {{"tools", listed}};
    } else if (method == "tools/call") {
        const auto name = params.value("name").toString();
        const auto tool = std::find_if(
            tools_.begin(), tools_.end(), [&name](const Tool& candidate) {
                return candidate.definition.value("name") == name;
            });
        if (tool == tools_.end()) {
            respond(socket, "200 OK", rpc_error(-32602, "Unknown tool", id));
            return;
        }
        const QPointer<QTcpSocket> client(&socket);
        const ToolReply reply = [client, id](QJsonObject data,
                                             QJsonArray content) {
            if (!client) return;
            const auto serialized =
                QJsonDocument(data).toJson(QJsonDocument::Compact);
            content.prepend(QJsonObject{
                {"type", "text"}, {"text", QString::fromUtf8(serialized)}});
            respond(*client,
                    "200 OK",
                    rpc_result(id,
                               {{"content", content},
                                {"structuredContent", data},
                                {"isError", data.contains("error")}}));
        };
        const auto raw_args = params.value("arguments");
        if (!raw_args.isUndefined() && !raw_args.isObject()) {
            tool_error(reply, "invalid_argument", "Expected object arguments");
            return;
        }
        const auto args = raw_args.toObject();
        auto remaining = args;
        for (const auto& parameter : tool->parameters) {
            const auto value = remaining.take(parameter.name);
            if (value.isUndefined() && !parameter.required) continue;
            if (!valid_argument(value, parameter)) {
                tool_error(reply,
                           "invalid_argument",
                           "Invalid or missing argument: " + parameter.name);
                return;
            }
        }
        if (!remaining.isEmpty()) {
            tool_error(reply,
                       "invalid_argument",
                       "Unknown argument: " + remaining.begin().key());
            return;
        }
        try {
            tool->handler(args, reply);
        } catch (const std::invalid_argument& error) {
            tool_error(
                reply, "invalid_argument", QString::fromUtf8(error.what()));
        } catch (const std::exception& error) {
            tool_error(
                reply, "operation_failed", QString::fromUtf8(error.what()));
        }
        return;
    } else if (method != "ping") {
        respond(socket, "200 OK", rpc_error(-32601, "Method not found", id));
        return;
    }
    respond(socket, "200 OK", rpc_result(id, result));
}

}  // namespace zsplat::viewer
