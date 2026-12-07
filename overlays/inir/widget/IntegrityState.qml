pragma Singleton
import QtQuick
import Quickshell
import Quickshell.Io

Singleton {
    id: root
    property bool shown: false
    property string state: "idle"
    readonly property bool busy: verifier.running || state === "checking"
    property string status: ""
    property string _wireInput: ""
    property string _expected: ""

    function open(): void {
        if (shown)
            return;
        state = "idle";
        status = "";
        shown = true;
    }

    function close(): void {
        shown = false;
        state = "idle";
        status = "";
        _wireInput = "";
        _expected = "";
        deadline.stop();
        if (verifier.running)
            verifier.running = false;
    }

    function invalidate(): void {
        if (!busy) {
            state = "idle";
            status = "";
        }
    }

    function valid(path: string, pin: string, allowed: bool): bool {
        return allowed && path.length <= 4096 && /^\/[^\x00\r\n]+\.mp4$/i.test(path) &&
            /^[0-9a-fA-F]{64}$/.test(pin);
    }

    function verify(path: string, pin: string, allowed: bool): void {
        if (!shown || busy || !valid(path, pin, allowed))
            return;
        const helper = Qt.resolvedUrl("verify-export.sh").toString();
        if (!helper.startsWith("file:///")) {
            finish("unavailable", qsTr("Local verifier helper is unavailable."));
            return;
        }
        _expected = pin.toLowerCase();
        _wireInput = path + "\n" + _expected + "\n";
        state = "checking";
        status = qsTr("Checking local bytes against the record and saved checksum…");
        deadline.restart();
        verifier.exec(["sh", decodeURIComponent(helper.slice(7))]);
    }

    function finish(result: string, message: string): void {
        deadline.stop();
        _wireInput = "";
        _expected = "";
        state = result;
        status = message;
    }

    Timer {
        id: deadline
        interval: 10000
        onTriggered: {
            root.finish("timeout", qsTr("The check timed out. No match was established."));
            verifier.running = false;
        }
    }
    Process {
        id: verifier
        stdinEnabled: true
        stdout: StdioCollector { id: reply }
        // Do not surface even error text that might include an input filename.
        stderr: StdioCollector {}
        onStarted: {
            if (!root.shown || root.state !== "checking") {
                verifier.running = false;
                return;
            }
            verifier.write(root._wireInput);
            root._wireInput = "";
        }
        onExited: (code, exitStatus) => {
            if (!root.shown || root.state !== "checking")
                return;
            if (code === 127) {
                root.finish("unavailable", qsTr("The local Deepfake verifier is unavailable."));
                return;
            }
            if (code !== 0 || exitStatus !== 0) {
                root.finish("unverified", qsTr("Not verified. The file, record or independently saved checksum did not match, or could not be read."));
                return;
            }
            try {
                if (reply.text.length > 8192)
                    throw Error("large reply");
                const data = JSON.parse(reply.text);
                if (data.matches !== true || data.expected_sha256_match !== true ||
                    data.verification !== "local bytes only; unsigned record" ||
                    data.record?.schema !== 1 || data.record?.sha256 !== root._expected)
                    throw Error("unsupported reply");
                root.finish("verified", qsTr("Local bytes match the unsigned record and your independently saved SHA-256."));
            } catch (_) {
                root.finish("unverified", qsTr("Not verified. The verifier did not return a supported pinned result."));
            }
        }
    }
}
