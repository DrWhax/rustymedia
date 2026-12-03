# rustymedia

A Linux video player written in pure Rust, with hardware video decoding provided by [i915-rs](https://github.com/DrWhax/i915-rs). Tested against Wayland.

## Supported Formats

- **Containers:** MP4 / M4V / MOV, MKV, WebM, MPEG-TS / M2TS, MPEG-PS / VOB, AVI, FLV, IVF, WMV / ASF, plus standalone WAV / FLAC / MP3 / Ogg / Opus / AAC / AC-3 / DTS
- **Video:** H.264, H.265 / HEVC (8-bit & 10-bit), VP8, VP9 (8-bit & 10-bit), AV1, MPEG-2, MJPEG, WMV2, WMV3, VC-1
- **Audio:** AAC, AC-3, E-AC-3 (DDP 5.1), DTS (Core 5.1), Opus, Vorbis, MP1 / MP2 / MP3, FLAC, ALAC, PCM (LE / BE / u8 / f32 / Blu-ray LPCM), ADPCM (MS / IMA), WMA v1 / v2
- **Subtitles:** SRT, WebVTT, ASS / SSA, Blu-ray PGS (`S_HDMV/PGS` / `.sup`), DVD VobSub (`S_VOBSUB` / `.idx`+`.sub`), MP4 `tx3g` / `wvtt` (embedded and external)
- **Playlists:** M3U / M3U8, folders, multi-file queue
- **Playback:** Zero-copy DMA-BUF, Catmull-Rom bicubic scaling, GPU deinterlacing, HDR10 / HLG → SDR tone-mapping (container + SPS VUI), GPU Video EQ & sharpen, HW seekbar hover thumbnails, WSOLA pitch-preserved speed, 200% soft-clipped volume boost, Night mode DRC, MP4 auto-rotate, embedded cover art, chapters, MPRIS2 (`mpris:artUrl`), idle inhibit, persistent resume

## Install

Requires a Rust toolchain and a local checkout of [`i915-rs`](https://github.com/DrWhax/i915-rs) (configured via `path` in `Cargo.toml`).

```bash
cargo build --release
# install binary + Linux .desktop file into ~/.local
./install.sh
```

## Usage

```bash
rustymedia                                  # open empty player
rustymedia video.mkv                        # play a file
rustymedia --reuse video.mkv                # open in an existing window
rustymedia --enqueue ep2.mkv                # append to an existing window's queue
rustymedia ep1.mkv ep2.mkv                  # play multiple files as a queue
rustymedia ./videos/                        # queue a folder
rustymedia playlist.m3u8                    # load an M3U/M3U8 playlist
rustymedia video.mp4 --sub subs.srt         # load with external subtitles
rustymedia --hw video.webm                  # require hardware decode (--sw for software)
rustymedia --probe video.mkv                # inspect tracks without opening GUI
```

## Controls

| Key | Action |
|---|---|
| `Space` / Click | Play / Pause |
| `Left` / `Right` | Seek `-5s` / `+5s` (`Shift` `±30s`, `Ctrl` prev/next chapter) |
| `.` | Step forward 1 frame (paused) |
| `Up` / `Down` / Scroll | Volume `+5%` / `-5%` |
| `M` | Mute |
| `[` / `]` | Playback speed `-0.25x` / `+0.25x` |
| `G` | Set / clear A-B loop (`A → B → Off`) |
| `R` | Rotate video (`+90°`) |
| `D` | Toggle GPU deinterlacing |
| `Shift+A` | Cycle aspect / fill (`Fit` / `Fill` / `16:9` / `4:3` / `2.35:1`) |
| `Shift+S` | Save screenshot to `~/Pictures` |
| `P` | Toggle queue panel |
| `N` / `PgDn` / `PgUp` | Next / Previous item in queue |
| `L` | Cycle repeat mode (`Off` / `All` / `One`) |
| `S` / `C` / `V` | Toggle subtitles / Cycle subtitle track |
| `Z` / `X` | Subtitle delay `-100ms` / `+100ms` |
| `A` | Cycle audio track |
| `O` / `Shift+O` | Open files / Add files to queue |
| `F` / Double-click | Fullscreen (`Esc` to exit) |
| `I` | Media info |
| `Q` | Quit |
