# deepfake

Linux **real-time face-swap CLI** wrapping [AlphaFace](https://github.com/andrewyu90/Alphaface_Official) research ([arXiv:2601.16429](https://arxiv.org/abs/2601.16429)).

Upstream AlphaFace is a **still/batch** research demo. This project adds a real application shell: webcam/video capture, face detect → swap → composite, presets, metrics, and OBS-friendly outputs (preview, file, FFmpeg pipe, optional GStreamer, v4l2loopback virtual cam).

## v0.4 development snapshot

AlphaFace remains the default. The experimental engine adds **genuine LivePortrait
neural head animation**, reusing capture, RIFE, recording, virtual-camera sinks,
consent and disclosure. Everything is driven from the CLI.

```bash
deepfake models list --experimental
deepfake models install liveportrait --yes
# Configure the pinned source and host optional dependencies first; see the guide.
deepfake webcam --engine experimental --mode head --reference avatar.png --frame-gen off
deepfake video -i input.mp4 -o head.mp4 --engine experimental --mode head --reference avatar.png
```

This is **0.4.0.dev0**, not a completed release. EditaLive has an isolated offline
adapter; its genuine full-body validation and remaining release gaps are tracked
in [STATUS.md](STATUS.md). PersonaLive installation is blocked by a missing
required official base checkpoint. Hybrid, DirectSwap and PixReenact are not
advertised as working engines.

- [Experimental setup and exact examples](docs/experimental-mode.md)
- [Model manifests, licenses and environments](docs/experimental-models.md)
- [Research audit through October 20, 2026](docs/research/experimental-engine-2026.md)
- [Measured RTX 4090 results and limitations](docs/benchmarks/experimental-rtx4090.md)

## Research & consent framing

This tool is for **research, VFX, avatars, filmmaking, consenting demos, and disclosed synthetic media**.

- **No anonymity claims.** Output is synthetic; disclose when required.
- A **one-time notice** on first run (remembered in `~/.config/deepfake/consent.json`; scripts can pre-accept with `DEEPFAKE_CONSENT_ACK=1`).
- **Synthetic-media watermark** on by default (`--no-watermark` to disable — you still must disclose by other means).
- Use **only** identities and footage you own or have consent to process.
- Misuse for non-consensual deepfakes, impersonation, fraud, or harassment is prohibited.

## Install

```bash
pip install -e ".[dev]"
# optional: pip install -e ".[gdown]"          # Drive downloads
# optional: pip install -e ".[insightface]"    # research fallback
deepfake --help
deepfake devices
deepfake models list
```

Nix: `nix develop` via `flake.nix` (CPU-friendly by default; CUDA/torch not forced).

Weights are **not** in this repo. Install explicitly:

```bash
deepfake models install alphaface --yes   # Drive weights — license undocumented; no redistribute
# fallback (NON-COMMERCIAL research models):
deepfake models install inswapper --yes
```

## Usage

```bash
deepfake webcam                         # FrameGen starts automatically
deepfake webcam -f person.png           # first run / change face (remembered)
deepfake virtualcam                     # virtual camera for OBS / browsers / calls
deepfake virtualcam -f person.png
deepfake video -i input.mp4 -f person.png -o output.mp4
deepfake video -i input.mp4 -f person.png   # writes input-deepfake.mp4 without replacing the input
deepfake devices
deepfake doctor                         # AlphaFace / CUDA / FrameGen / IPC
deepfake benchmark                      # AlphaFace + FrameGen pipeline on this GPU
deepfake config show
```

**Defaults:** AI frame generation is **on** (`auto`). Escape hatches for debugging:

```bash
deepfake webcam --frame-gen off
deepfake webcam --frame-gen 3x --output-fps 120
```

The last `-f` / `--source` is remembered in `~/.config/deepfake/settings.json`.
Preferences live in `~/.config/deepfake/config.toml` (created on first run):

```toml
frame_generation = "auto"
gpu = "auto"
preset = "balanced"
encoder = "auto"
preview = true
```

### Atomic, no-overwrite offline exports

```bash
deepfake video -i input.mp4 -f avatar.png -o export.mp4 --atomic-export
```

Use this option for an ordinary offline MP4 with disclosure enabled.
It stages the output privately beside the destination and publishes the completed
file after the encoder closes successfully. It refuses any existing destination,
including a file that appears while encoding is in progress. The destination
directory must already exist and its filesystem must support hard links. The
option does not support preview, custom sinks or experimental adapters. A killed
process can leave a private temporary directory; the final filename is never an
in-progress file. Without this option, an output can be overwritten.

### Optional local integrity record

```bash
deepfake video -i input.mp4 -f avatar.png -o export.mp4 --atomic-export --provenance
deepfake verify-export export.mp4
# Optional: require a SHA-256 you saved separately before exchanging the file.
deepfake verify-export export.mp4 --expect-sha256 "$previously_saved_sha256"
```

The opt-in `export.mp4.provenance.json` records the SHA-256, byte count and that
the synthetic-media watermark was enabled during export. It does not include
input paths, identities, prompts, or device information. Verification matches
the current MP4 bytes against the record. It does not inspect the watermark,
establish consent or origin, or provide a signature. Without a separately saved
checksum it cannot detect coordinated replacement of both files. Provide
`--expect-sha256` from a trusted earlier copy or independent record to require
both the MP4 and sidecar to match that value. Do not obtain the expected
checksum from the same untrusted sidecar you are verifying.

The MP4 and JSON are published separately and neither is overwritten. If the
sidecar cannot be published after the export succeeds, the complete MP4 is kept
and the CLI reports an error rather than claiming a matching pair.

### Publish a video and receipt together

On Linux, choose a new directory under an existing parent:

```bash
deepfake video -i input.mp4 -f avatar.png --atomic-bundle ./disclosed-export
deepfake verify-export ./disclosed-export/video.mp4
```

This option replaces `-o`, `--atomic-export`, and `--provenance`. It requires the
watermark and the ordinary offline encoder with no preview or custom sinks.
The watermark can use two lines on narrow frames. If a frame cannot fit
the synthetic-media label, export fails before publishing the bundle.
The private bundle appears in a single no-replace directory rename after the
MP4 structure is checked and the unsigned receipt is staged. It contains only
`video.mp4` and `video.mp4.provenance.json`. Existing paths, including empty
directories or dangling symlinks, are never replaced. Unsupported Linux
filesystems fail without publishing the bundle. A stop before publication
or an ordinary error removes staging; a hard kill can leave private
temporary data. Atomic visibility is not a power-loss durability guarantee.
The receipt is still only a local unsigned checksum and disclosure setting.

To verify a received or moved bundle, supply the SHA-256 you saved or
received separately from the pair (for example, from the original export
summary over a trusted channel):

```bash
deepfake verify-bundle ./disclosed-export --expect-sha256 "$trusted_sha256"
```

This checks exact names, a regular nonlinked MP4 up to 4 GiB, its ordinary
MP4 structure, the unsigned receipt and the independent byte digest.
It does not initialize Deepfake state, decode pixels, or trust a checksum
copied from the same untrusted receipt. It does not verify authorship,
consent, disclosure or authenticity.

### Optional detached bundle signature

On Linux with a trusted local OpenSSL 3 executable on PATH, an owner-only
unencrypted Ed25519 private key can explicitly sign a verified bundle.
Keep the signature outside the canonical two-entry directory:

```bash
deepfake sign-bundle ./disclosed-export --expect-sha256 "$trusted_sha256"   --private-key ./signing-private.pem -o ./disclosed-export.sig
deepfake verify-bundle-signature ./disclosed-export --expect-sha256 "$trusted_sha256"   --public-key ./trusted-public.pem --signature ./disclosed-export.sig
```

The 64-byte detached signature binds the exact video/checksum and receipt
bytes, with a Deepfake bundle format identifier. No signature or key is
created by default, keys are never copied into exports, and an existing
signature path is not replaced. Obtain the public key through a channel
you already trust. A valid signature establishes key control and byte
integrity only, not signer identity, consent, origin, or whether a
disclosure claim is true. Unsigned verification remains available.

### Check multiple exports

```bash
deepfake verify-exports first.mp4 second.mp4 third.mp4
```

Pass up to 16 explicit local files. The JSON report gives one status per
argument in order, without repeating paths or sidecar contents. It checks
all listed files even if one is missing or fails verification. Exit status
is 0 when all match, 1 when any fails, and 2 for invalid command usage.
No files are changed. A match means the bytes agree with the corresponding
unsigned record, not that the video's origin, disclosure or consent is verified.

### Inspect local export headers

```bash
deepfake inspect-export export.mp4
deepfake inspect-export export.mp4 --expect-width 1920 --expect-height 1080 --expect-fps 30000/1001
```

The read-only JSON report shows the H.264 stream dimensions, declared frame
rate and duration, and number of audio streams. Optional expectations make
the command exit 1 on a mismatch. It accepts regular local MP4-family files
up to 4 GiB with one H.264 video stream and at most one audio stream. It needs
a modern FFprobe build with seekable `fd:` input; it does not fall back to URL
or filesystem protocols inside the demuxer.

This is a header check, not a full decode, a frame count, a content review,
or verification of a watermark, signature, identity or origin.

### AI frame generation (automatic)

Doubles or triples the presented frame rate by **interpolating** between swapped
frames with RIFE instead of duplicating frames. Generated frames are real
in-betweens; held/late frames are reported separately in metrics.

```bash
deepfake models install rife --yes                   # ~74 MB, MIT, SHA-256 pinned
deepfake webcam                                      # auto FrameGen (default)
deepfake webcam --frame-gen 2x
deepfake webcam --frame-gen 3x
deepfake webcam --output-fps 60
deepfake virtualcam --preset latency
deepfake video -i in.mp4 -f person.png -o out60.mp4
```

| Flag | Meaning |
|---|---|
| `--frame-gen [auto\|2x\|3x\|4x\|off]` | default **auto** (on); `off` disables |
| `--no-frame-gen` | force off |
| `--output-fps 60\|120` | target presented rate |
| `--frame-gen-backend rife` | backend (pluggable) |
| `--frame-gen-model 4.25\|4.25.lite\|4.26` | RIFE variant (from `--preset`) |
| `--preset latency\|balanced\|quality` | latency budget + RIFE + swap precision |

If FrameGen fails to initialize, Deepfake **falls back** to native AlphaFace
output, warns in the CLI, and keeps running.

Historical project measurements on an RTX 4090 (30 fps camera, 2026-09-22;
not revalidated as these exact configurations in the development snapshot):

| Res | Mode | Output fps (new frames) | Capture→sink latency |
|---|---|---|---|
| 720p | off | 30.0 | 28 ms |
| 720p | 2x | 59.5 | 82 ms |
| 720p | 3x | 89.7 | 87 ms |
| 1080p | off | 30.0 | 31 ms |
| 1080p | 2x | 59.4 | 128 ms |

Design, backend comparison, pacing and full numbers: [docs/frame-generation.md](docs/frame-generation.md).

### Presets

| Preset | Intent |
|--------|--------|
| `low-latency` (alias `latency`) | 640×480 @ 30, sparse detect, light blend |
| `balanced` | 960×540 @ 24, color match (default) |
| `high-quality` (alias `quality`) | 1280×720 @ 24, multi-face, stronger temporal smooth |

### Controls (common flags)

`--device`, `--input-device`, `--output-device`, `--width/--height/--fps`, `--face-index`, `--multi-face`, `--blend-feather`, `--color-match`, `--temporal-smooth`, `--backend auto|alphaface|inswapper|passthrough`, `--watermark`, `--ffmpeg-out`, `--gstreamer`, `--preview`.

### Outputs

- Preview window (OpenCV)
- Saved video (`-o`)
- FFmpeg raw pipe (`--ffmpeg-out …`)
- GStreamer (errors with install hint if `gst-launch-1.0` missing)
- v4l2loopback virtual webcam (`virtualcam` / `--output-device`)

### Live metrics

Once per second: camera fps, swap fps and latency, output fps (new frames
only), frame-generation cost per frame, generated/held/late counts, queue
depth, capture→sink latency, dropped source frames, GPU utilisation and VRAM.

### Virtual camera (v4l2loopback)

`deepfake virtualcam` auto-detects a v4l2loopback device (preferring one
labelled `deepfake`) and announces the real output rate with
`v4l2loopback-ctl set-fps`, so OBS/browsers timestamp 60 fps frame-generated
output correctly. On NixOS:

```nix
{ config, pkgs, ... }:
let v4l2loopback = config.boot.kernelPackages.v4l2loopback; in {
  boot.extraModulePackages = [ v4l2loopback ];
  boot.kernelModules = [ "v4l2loopback" ];
  boot.extraModprobeConfig = ''options v4l2loopback devices=1 video_nr=10 card_label="deepfake" exclusive_caps=1'';
  # allow the `video` group to set the announced frame rate
  services.udev.extraRules = ''
    ACTION=="add", SUBSYSTEM=="video4linux", ATTR{name}=="deepfake", RUN+="${pkgs.coreutils}/bin/chgrp video /sys%p/format", RUN+="${pkgs.coreutils}/bin/chmod g+w /sys%p/format"
  '';
  environment.systemPackages = [ v4l2loopback.bin ];
}
```

After `nixos-rebuild switch` the module loads at boot; to load it right away:
`sudo env MODULE_DIR=/run/current-system/kernel-modules/lib/modules modprobe v4l2loopback`.
Other distros: `sudo modprobe v4l2loopback devices=1 video_nr=10 card_label=deepfake exclusive_caps=1`.

## Models & licenses

| Model | Code | Weights | Notes |
|-------|------|---------|-------|
| **alphaface** | MIT (upstream) | **Undocumented** (Google Drive) | We **refuse to redistribute** weights; installer downloads with `--yes` ack + checksum record |
| **inswapper** | MIT (InsightFace code) | **Non-commercial** research | Fallback behind `models install`; commercial use needs InsightFace license |
| **rife** | MIT (Practical-RIFE; vs-rife refactor) | MIT | Frame generation; SHA-256 verified, converted to safetensors |

Our wrapper code is **MIT**. We do **not** relicense AlphaFace. See [NOTICE](NOTICE).

## Pipeline (honest)

1. Open webcam/video via OpenCV  
2. Detect faces (OpenCV Haar; YuNet/InsightFace optional)  
3. Call AlphaFace when installed **or** InsightFace inswapper **or** clear error with install instructions  
4. Composite (oval mask, LAB colour match, motion-aware temporal smoothing)  
5. Optional RIFE frame generation on its own CUDA stream + paced output  
6. Disclosure watermark on every presented frame  
7. Output to window / file / ffmpeg / gstreamer / v4l2loopback  

See [STATUS.md](STATUS.md) for what works on a CUDA-less box vs with weights.

## Citation

```bibtex
@article{yu2026alphaface,
  title={AlphaFace: High Fidelity and Real-time Face Swapper Robust to Facial Pose},
  author={Yu, Jongmin and Oh, Hyeontaek and Sun, Zhongtian and Aviles-Rivero, Angelica I and Jeon, Moongu and Yang, Jinhong},
  journal={arXiv preprint arXiv:2601.16429},
  year={2026}
}
```

- Paper: https://arxiv.org/abs/2601.16429  
- Code: https://github.com/andrewyu90/Alphaface_Official  

## License

MIT for **this** repository — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
