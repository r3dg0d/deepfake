# Renaissance release notes: Deepfake

**Unreleased local changes** on `renaissance/deepfake-invalid-ack`. The project
remains `0.4.0.dev0`; no release or live rollout is implied.

## Highlights

- Malformed persisted notice acknowledgements are rejected. Acknowledging a
  notice is not proof that anyone agreed to have their identity processed.
- FFmpeg finalization failures propagate to the CLI, stalled recorder processes
  are reaped, and offline export success is reported only after finalization.
- Disclosed, ordinary offline MP4 exports can opt into private staging and
  no-overwrite publication. Optional `--provenance` writes a local, unsigned
  integrity record containing the MP4 SHA-256, size, and watermark-enabled
  setting. It excludes input paths, identities, prompts and device data.
- `status --json` and the optional standalone Quickshell card expose limited
  session state and frame counts without opening camera or media files or
  sending control commands. Stale, unsupported or invalid status is not
  rendered as a running session.

## Offline verification

With cached development dependencies, these commands run the CPU suite or just
the offline export checks:

```sh
nix develop --offline --command pytest -q
nix develop --offline --command pytest -q tests/test_offline_export.py
```

The recorded CPU suite at the integrity-record change passed **108 tests**,
with **1 skipped and 4 deselected**. The actual offline CLI was exercised with
generated gray video, a geometric PNG, CPU passthrough, OpenCV and FFmpeg/libx264.
FFprobe independently counted eight decodable frames and Python checked the
file hash. Coverage included refusing an occupied destination, a late sidecar
collision, a changed byte without a size change, a missing file and a malformed
record. No live camera, identity model, real person, or GPU was used.

## Integrity and release limits

`verify-export` checks whether an MP4 matches its accompanying unsigned
record. It does **not** verify consent, origin, the visible watermark, or a
digital signature. Anyone who can replace both files can create a new matching
pair. The MP4 and sidecar are published separately; a failed sidecar publish keeps
the already complete MP4 and reports an error. Same-filesystem hard links are
required by the atomic export path, and this does not guarantee durability after
a crash or power loss. The scope excludes experimental backends, live inference,
real-person quality and performance. See the [README](../README.md) and
[status card notes](../overlays/quickshell/README.md).

For a saved synthetic baseline or an exchanged offline export,
`verify-export --expect-sha256 HEX` also requires a separately trusted SHA-256.
A replacement MP4 and its freshly rewritten unsigned sidecar can still pass
ordinary verification, but fail when compared with the original saved hash.
This is byte-level verification only: it does not inspect images or establish
consent, authorship, disclosure, or origin.

A session-targeted Stop during final offline encoding or sync now cancels an
`--atomic-export` before it is linked into place. The temporary MP4 is
removed, no provenance sidecar or success summary is written, and the
session stops. Cancellation is cooperative; after the publication check,
a stop can be too late. This does not change direct, non-atomic output or
guarantee cleanup after an uncatchable process kill.

An atomic export now checks for a bounded, non-fragmented MP4 envelope
before publishing, even if the encoder reported success. Truncated boxes
or a missing movie index cause the staged video to be removed without
publishing an MP4 or optional integrity record. This structural check is
not a full decode, a watermark inspection, or proof of authenticity.

`video --atomic-bundle DIRECTORY` is a separate Linux opt-in that makes the
final MP4 and its unsigned receipt visible together under a new private
directory. It uses an atomic no-replace rename, with no overwrite fallback.
The legacy `--atomic-export --provenance` behavior is unchanged.
