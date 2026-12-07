# Optional Deepfake status card

From this checkout, with QuickShell 0.3 and this version of `deepfake` on PATH:

```sh
deepfake status --json
quickshell --path ./overlays/quickshell/shell.qml
```

The card is a standalone, read-only display. It is not installed or added to
iNiR automatically. It never opens a camera or media file, displays an image,
starts or stops processing, switches identities, or sends control messages.

The card reads state and only the two counts explicitly reported by the
backend. **Native** means output keyframes made without interpolation, not
unedited camera footage. **Interpolated** means frames produced by the
interpolator. Held repeats are not counted. Missing metrics show
“unavailable.” Watermark state is a setting, not a guarantee of disclosure;
notice acknowledgement is not verification of someone's consent.

An active state must belong to the matching live process instance and have
updated in the last 10 seconds. A dead process, stale heartbeat, previous
version without process identity, or an unreadable/malformed status sample
shows “Status unavailable.” A startup or long operation that does not publish
within this window can also show “Status unavailable” rather than guessing.
