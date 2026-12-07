import QtQuick
import Quickshell
import Quickshell.Io

ShellRoot {
    id: root

    property string phase: "Checking session…"
    property string disclosure: "Synthetic media · read-only"
    property string counts: ""
    property color accent: "#a9ebd1"
    property bool expired: false
    readonly property var states: ({
        idle: "No session", starting: "Starting", running: "Running",
        processing: "Processing", paused: "Paused", stopping: "Stopping",
        stopped: "Stopped", error: "Session ended with an error", unavailable: "Status unavailable"
    })
    readonly property var modes: ({
        webcam: "Live preview", virtualcam: "Virtual camera", video: "Video file"
    })

    function count(value) {
        return Number.isSafeInteger(value) && value >= 0 ? String(value) : "unavailable";
    }

    function unavailable() {
        root.phase = "Status unavailable";
        root.disclosure = "Synthetic media · read-only";
        root.counts = "";
        root.accent = "#ffc29d";
    }

    Process {
        id: status
        command: ["deepfake", "status", "--json"]
        stdout: StdioCollector { id: reply }

        onExited: (code, exitStatus) => {
            deadline.stop();
            try {
                if (root.expired || code !== 0 || exitStatus !== 0)
                    throw new Error("status command failed");
                const data = JSON.parse(reply.text);
                if (data.schema !== 1 || !Object.prototype.hasOwnProperty.call(root.states, data.state))
                    throw new Error("invalid status schema");
                if (data.state === "unavailable") {
                    root.unavailable();
                    return;
                }
                root.phase = root.states[data.state];
                root.accent = data.state === "error" ? "#ffc29d" : "#a9ebd1";
                if (Object.prototype.hasOwnProperty.call(root.modes, data.mode)) {
                    const watermark = data.watermark === "enabled" ? "Watermark enabled"
                        : data.watermark === "disabled" ? "Watermark off" : "Watermark unknown";
                    const notice = data.notice_acknowledged === true ? "Notice acknowledged" : "Notice unverified";
                    root.disclosure = root.modes[data.mode] + " · " + watermark + "\n" + notice;
                    root.counts = "Native: " + root.count(data.native_frames)
                        + "   Interpolated: " + root.count(data.interpolated_frames);
                } else {
                    root.disclosure = "Synthetic media · read-only";
                    root.counts = "";
                }
            } catch (err) {
                root.unavailable();
            }
        }
    }

    Timer {
        id: deadline
        interval: 1500
        onTriggered: {
            root.expired = true;
            if (status.running)
                status.signal(9);
            root.unavailable();
        }
    }

    Timer {
        interval: 2000
        running: true
        repeat: true
        triggeredOnStart: true
        onTriggered: {
            if (!status.running) {
                root.expired = false;
                deadline.restart();
                status.running = true;
            }
        }
    }

    PanelWindow {
        anchors { top: true; right: true }
        margins { top: 12; right: 12 }
        implicitWidth: 320
        implicitHeight: card.implicitHeight + 2
        exclusiveZone: 0
        color: "transparent"

        Rectangle {
            anchors.fill: parent
            radius: 13
            color: "#ee151928"
            border.color: "#393f58"

            Column {
                id: card
                width: parent.width
                padding: 12
                spacing: 4

                Text { text: "DEEPFAKE   /   SYNTHETIC MEDIA"; color: "#afbadc"; font.pixelSize: 11; font.letterSpacing: 1 }
                Text { text: root.phase; color: root.accent; font.pixelSize: 16; font.bold: true }
                Text { text: root.disclosure; color: "#e6ebfa"; font.pixelSize: 12; textFormat: Text.PlainText }
                Text { text: root.counts; visible: text.length > 0; color: "#e6ebfa"; font.pixelSize: 12 }
            }
        }
    }
}
