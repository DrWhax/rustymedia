mod audio;
mod config;
mod demux;
mod gui;
mod platform;
mod player;
mod playlist;
mod subtitles;
mod thumbs;
mod video;

use anyhow::{Context, Result};
use clap::Parser;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "rustymedia",
    version,
    about = "Pure-Rust Linux video player with Intel Gen12 i915-rs hardware decoding, egui GUI, and subtitles"
)]
struct Cli {
    /// Video files, folders, or M3U/M3U8 playlists to open
    files: Vec<PathBuf>,

    /// External subtitle file to load (.srt, .vtt, .ass, .ssa)
    #[arg(long, short = 's')]
    sub: Option<PathBuf>,

    /// Require hardware video decoding via i915-rs
    #[arg(long, conflicts_with = "sw")]
    hw: bool,

    /// Prefer software video decoding when available
    #[arg(long, conflicts_with = "hw")]
    sw: bool,

    /// Override DRM render node path (default: /dev/dri/renderD128)
    #[arg(long)]
    render_node: Option<String>,

    /// Reuse an already-running RustyMedia window if available
    #[arg(long)]
    reuse: bool,

    /// Append files to an already-running RustyMedia window's queue
    #[arg(long)]
    enqueue: bool,

    /// Probe container tracks and exit without opening the GUI
    #[arg(long)]
    probe: bool,

    /// Decode video/audio/subtitles headlessly to verify and benchmark playback
    #[arg(long)]
    benchmark: bool,

    /// Maximum video frames to decode in --benchmark mode (0 = all)
    #[arg(long, default_value_t = 0)]
    max_frames: usize,

    /// Save a specific decoded frame as a PPM image in --benchmark mode
    #[arg(long)]
    dump_ppm: Option<PathBuf>,

    /// 0-based frame index to dump with --dump-ppm (default: 0)
    #[arg(long, default_value_t = 0)]
    dump_frame_idx: usize,

    /// Seek to this timestamp (seconds) before decoding in --benchmark mode
    #[arg(long)]
    seek_secs: Option<f64>,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();

    let pref = if cli.hw {
        video::DecodePreference::HardwareOnly
    } else if cli.sw {
        video::DecodePreference::SoftwareOnly
    } else {
        video::DecodePreference::Auto
    };

    if cli.probe {
        let file = cli
            .files
            .first()
            .map(|p| p.as_path())
            .context("--probe requires a media file path")?;
        return run_probe(file);
    }

    if cli.benchmark {
        let file = cli
            .files
            .first()
            .map(|p| p.as_path())
            .context("--benchmark requires a media file path")?;
        return run_benchmark(
            file,
            cli.sub.as_deref(),
            pref,
            cli.render_node.as_deref(),
            cli.max_frames,
            cli.dump_ppm.as_deref(),
            cli.dump_frame_idx,
            cli.seek_secs,
        );
    }

    if (cli.reuse || cli.enqueue) && !cli.files.is_empty() {
        if platform::try_send_to_running_instance(&cli.files, cli.enqueue) {
            return Ok(());
        }
    }

    gui::run_gui(gui::AppLaunchConfig {
        initial_files: cli.files,
        initial_subtitle: cli.sub,
        decode_pref: pref,
        render_node: cli.render_node,
    })
}

fn run_probe(path: &Path) -> Result<()> {
    let demux = demux::open_demuxer(path)?;
    let info = demux.info();
    println!("File      : {}", path.display());
    println!("Container : {}", info.container);
    if let Some(ref title) = info.title {
        println!("Title     : {title}");
    }
    if let Some(dur) = info.duration {
        println!("Duration  : {:.3}s", dur.as_secs_f64());
    }
    println!("Video tracks ({}):", info.video_tracks.len());
    for v in &info.video_tracks {
        let hdr = if v.color.is_hdr() { " HDR" } else { "" };
        let ilace = if v.interlaced { " interlaced" } else { "" };
        let rot = if v.rotation_deg != 0 {
            format!(" rot={}°", v.rotation_deg)
        } else {
            String::new()
        };
        println!(
            "  [id={}] {} {}x{} fps={:?}{}{}{} extradata={}B",
            v.id,
            v.codec,
            v.width,
            v.height,
            v.fps.map(|f| (f * 100.0).round() / 100.0),
            hdr,
            ilace,
            rot,
            v.extradata.len()
        );
    }
    println!("Audio tracks ({}):", info.audio_tracks.len());
    for a in &info.audio_tracks {
        println!(
            "  [id={}] {} {}Hz {}ch {}bit extradata={}B",
            a.id,
            a.codec,
            a.sample_rate,
            a.channels,
            a.bits_per_sample,
            a.extradata.len()
        );
    }
    println!("Subtitle tracks ({}):", info.subtitle_tracks.len());
    for s in &info.subtitle_tracks {
        println!(
            "  [id={}] {} lang={:?} name={:?} extradata={}B",
            s.id,
            s.codec,
            s.language,
            s.name,
            s.extradata.len()
        );
    }
    if let Some(ref art) = info.cover_art {
        println!("Cover art : {} bytes", art.len());
    }
    if !info.chapters.is_empty() {
        println!("Chapters ({}):", info.chapters.len());
        for (i, ch) in info.chapters.iter().enumerate() {
            println!("  [{:>2}] {:>8.2}s  {}", i + 1, ch.start_ns as f64 / 1e9, ch.title);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_benchmark(
    path: &Path,
    sub_path: Option<&Path>,
    pref: video::DecodePreference,
    render_node: Option<&str>,
    max_frames: usize,
    dump_ppm: Option<&Path>,
    dump_frame_idx: usize,
    seek_secs: Option<f64>,
) -> Result<()> {
    let mut demux = demux::open_demuxer(path)?;
    let info = demux.info().clone();

    if let Some(s) = seek_secs {
        demux.seek((s.max(0.0) * 1e9) as i64)?;
    }

    let zero_copy = dump_ppm.is_none();
    let mut vdec = info
        .video_tracks
        .first()
        .map(|vt| video::create_video_decoder(vt, pref, render_node, zero_copy))
        .transpose()?;
    let vid_id = info.video_tracks.first().map(|v| v.id);

    let mut adec = info
        .audio_tracks
        .first()
        .map(audio::create_audio_decoder)
        .transpose()?;
    let aud_id = info.audio_tracks.first().map(|a| a.id);

    let mut sub_tracks: Vec<subtitles::SubtitleTrack> = info
        .subtitle_tracks
        .iter()
        .enumerate()
        .map(|(i, st)| {
            let mut t = subtitles::SubtitleTrack::new_embedded(
                st.display_label(i),
                st.id,
                st.codec,
                &st.extradata,
            );
            if let Ok(Some(pkts)) = demux.preload_subtitles(st.id) {
                for p in &pkts {
                    t.push_packet(p);
                }
            }
            t
        })
        .collect();
    if let Some(sp) = sub_path {
        sub_tracks.push(subtitles::SubtitleTrack::from_file(sp)?);
    }

    let t0 = Instant::now();
    let mut video_frames = 0usize;
    let mut audio_samples = 0usize;
    let mut dumped = false;
    let mut last_dims = (0u32, 0u32, 8u8);

    while let Some(pkt) = demux.next_packet()? {
        match pkt.kind {
            demux::TrackKind::Video if Some(pkt.track_id) == vid_id => {
                if let Some(ref mut d) = vdec {
                    let frames = d.decode(&pkt)?;
                    for f in frames {
                        let idx = video_frames;
                        video_frames += 1;
                        last_dims = (f.width, f.height, f.bit_depth);
                        if !dumped && idx == dump_frame_idx {
                            if let Some(ppm_path) = dump_ppm {
                                write_ppm(ppm_path, &f)?;
                                dumped = true;
                            }
                        }
                    }
                    if max_frames > 0 && video_frames >= max_frames {
                        break;
                    }
                }
            }
            demux::TrackKind::Audio if Some(pkt.track_id) == aud_id => {
                if let Some(ref mut d) = adec {
                    if let Some(chunk) = d.decode(&pkt)? {
                        audio_samples += chunk.samples.len() / chunk.channels.max(1) as usize;
                    }
                }
            }
            demux::TrackKind::Subtitle => {
                for st in &mut sub_tracks {
                    if st.source_track_id == Some(pkt.track_id) {
                        st.push_packet(&pkt);
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(ref mut d) = vdec {
        for f in d.flush()? {
            let idx = video_frames;
            video_frames += 1;
            last_dims = (f.width, f.height, f.bit_depth);
            if !dumped && idx == dump_frame_idx {
                if let Some(ppm_path) = dump_ppm {
                    write_ppm(ppm_path, &f)?;
                    dumped = true;
                }
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let fps = if elapsed > 0.0 {
        video_frames as f64 / elapsed
    } else {
        0.0
    };
    let sub_cues: usize = sub_tracks.iter().map(|t| t.cues.len()).sum();

    println!(
        "OK | {} | video={} ({}x{} {}b, {} frames in {:.3}s = {:.1} fps) | audio={} ({} frames) | subtitles={} tracks ({} cues)",
        info.container,
        vdec.as_ref().map(|d| d.backend_name()).unwrap_or("none"),
        last_dims.0,
        last_dims.1,
        last_dims.2,
        video_frames,
        elapsed,
        fps,
        adec.as_ref()
            .map(|d| d.codec_name())
            .unwrap_or_else(|| "none".into()),
        audio_samples,
        sub_tracks.len(),
        sub_cues,
    );
    Ok(())
}

fn write_ppm(path: &Path, frame: &video::VideoFrame) -> Result<()> {
    let rgba = frame.to_rgba8();
    let mut f = std::fs::File::create(path)?;
    write!(f, "P6\n{} {}\n255\n", frame.width, frame.height)?;
    let mut rgb = Vec::with_capacity((frame.width * frame.height * 3) as usize);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    f.write_all(&rgb)?;
    Ok(())
}
