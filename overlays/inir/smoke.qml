// Packaged controls only; run inside scripts/smoke-inir-integrity.sh.
import QtQuick
import Quickshell
import Quickshell.Io
import "widget"

ShellRoot {
    id: shell
    readonly property string mode: Quickshell.env("INTEGRITY_CASE")
    property int phase: 0

    FloatingWindow {
        title: "Private integrity card acceptance"
        implicitWidth: 270
        implicitHeight: 80
        IntegrityCard { id: card; anchors.centerIn: parent }
    }
    Loader { id: service; source: "widget/IntegrityService.qml" }
    Process {
        id: keyboard
        command: ["wtype", "-P", "space", "-s", "70", "-p", "space"]
    }

    function find(item, name) {
        if (item.objectName === name)
            return item;
        for (const child of item.children) {
            const match = find(child, name);
            if (match)
                return match;
        }
        return null;
    }
    function fail(message) {
        console.error(mode + " at " + phase + ": " + message);
        Qt.exit(1);
    }

    Timer {
        interval: 100
        running: true
        repeat: true
        onTriggered: {
            const window = service.item?.window;
            if (!window)
                return;
            if (shell.phase === 0 && card.Window.window?.active) {
                if (window.visible || IntegrityState.busy || IntegrityState.status)
                    return shell.fail("opened or verified without input");
                shell.phase = 1;
                card.forceActiveFocus(Qt.TabFocusReason);
                return;
            }
            if (shell.phase === 1 && card.visualFocus) {
                shell.phase = 2;
                if (shell.mode === "match")
                    keyboard.running = true;
                else
                    card.click();
                return;
            }
            if (shell.phase === 6) {
                const path = shell.find(window.contentItem, "deepfakeIntegrityPath");
                const pin = shell.find(window.contentItem, "deepfakeIntegrityPin");
                if (!window.visible && !path?.text && !pin?.text && !IntegrityState.status) {
                    console.info("PASS packaged native integrity widget: " + shell.mode);
                    Qt.exit(0);
                }
                return;
            }
            if (!window.visible)
                return;
            const scene = window.contentItem;
            const path = shell.find(scene, "deepfakeIntegrityPath");
            const pin = shell.find(scene, "deepfakeIntegrityPin");
            const permission = shell.find(scene, "deepfakeIntegrityPermission");
            const verify = shell.find(scene, "deepfakeIntegrityVerify");
            const result = shell.find(scene, "deepfakeIntegrityResult");
            const close = shell.find(scene, "deepfakeIntegrityClose");
            if (!path || !pin || !permission || !verify || !result || !close)
                return;
            if (shell.phase === 2) {
                if (verify.enabled || IntegrityState.state !== "idle" ||
                    path.echoMode !== TextInput.Password || pin.echoMode !== TextInput.Password ||
                    !path.Accessible.name || !pin.Accessible.name)
                    return shell.fail("initial action not protected or inputs not accessible and masked");
                shell.phase = 3;
                path.text = shell.mode === "missing-file" ? "/private/missing.mp4" : "/private/synthetic-copy.mp4";
                pin.text = "invalid";
                permission.checked = true;
            } else if (shell.phase === 3) {
                if (verify.enabled)
                    return shell.fail("bad pin was accepted");
                shell.phase = 4;
                pin.text = shell.mode === "mismatch"
                    ? "0".repeat(64) : Quickshell.env("TRUSTED_FIXTURE_PIN");
                permission.checked = false;
            } else if (shell.phase === 4) {
                if (verify.enabled || IntegrityState.state !== "idle")
                    return shell.fail("did not require authorization");
                shell.phase = 5;
                permission.checked = true;
            } else if (shell.phase === 5 && IntegrityState.state === "idle") {
                if (!verify.enabled)
                    return shell.fail("valid explicit inputs were not accepted");
                verify.click();
            } else if (shell.phase === 5 && !IntegrityState.busy) {
                const expected = shell.mode === "match" ? "verified" : shell.mode === "missing-cli" ? "unavailable" : "unverified";
                if (IntegrityState.state !== expected || !result.text ||
                    result.text.includes("/private/") || result.text.includes(Quickshell.env("TRUSTED_FIXTURE_PIN")) ||
                    result.textFormat !== Text.PlainText ||
                    (shell.mode === "match" && !result.text.includes("unsigned record")))
                    return shell.fail("bad/unredacted status: " + result.text);
                if (shell.mode === "match") {
                    shell.phase = 7;
                    path.text = "/private/another-synthetic.mp4";
                } else {
                    shell.phase = 6;
                    close.click();
                }
            } else if (shell.phase === 7) {
                if (IntegrityState.state !== "idle" || result.text || IntegrityState.busy)
                    return shell.fail("editing the path retained a stale match");
                shell.phase = 6;
                close.click();
            }
        }
    }
    Timer {
        interval: 10000
        running: true
        onTriggered: shell.fail("timed out")
    }
}
