//! OpenGL (`glow`) GPU-accelerated YUV -> RGB renderer for NV12, P010 (10-bit), and I420 frames.
//!
//! On Linux/Wayland with Mesa EGL, imports `i915-rs` Y-tiled NV12/P010 DMA-BUF surfaces directly
//! as `GL_TEXTURE_2D` planes via `EGL_EXT_image_dma_buf_import_modifiers` + `GL_OES_EGL_image`,
//! avoiding all CPU readback and `glTexSubImage2D` uploads. Falls back automatically to texture
//! uploads for software decoders (WMV2/WMV3/VC-1/VP8-SW) or non-EGL platforms.

use crate::demux::{ColorInfo, ColorMatrix, ColorPrimaries, ColorTransfer};
use crate::video::{PixelFormat, VideoFrame};
use eframe::glow::{self, HasContext};
use std::sync::Arc;

#[cfg(target_os = "linux")]
use crate::video::DmabufSurface;
#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::ffi::{CStr, c_char, c_int, c_void};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;

const VERT_SRC: &str = r#"#version 330 core
out vec2 v_uv;
uniform int u_rotation;
void main() {
    // Fullscreen triangle covering clip space [-1, 1]
    vec2 pos = vec2(
        (gl_VertexID == 1) ? 3.0 : -1.0,
        (gl_VertexID == 2) ? 3.0 : -1.0
    );
    vec2 uv = vec2((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    if (u_rotation == 1) {
        uv = vec2(uv.y, 1.0 - uv.x);
    } else if (u_rotation == 2) {
        uv = vec2(1.0 - uv.x, 1.0 - uv.y);
    } else if (u_rotation == 3) {
        uv = vec2(1.0 - uv.y, uv.x);
    }
    v_uv = uv;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"#;

const FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_tex_y;
uniform sampler2D u_tex_u;
uniform sampler2D u_tex_v;
// 0 = NV12, 1 = P010, 2 = I420
uniform int u_format;
// 0 = BT.601 (SD), 1 = BT.709 (HD+), 2 = BT.2020 (UHD/HDR)
uniform int u_matrix;
// 0 = Limited range, 1 = Full range
uniform int u_full_range;
// 0 = SDR, 1 = ST.2084 PQ (HDR10), 2 = HLG
uniform int u_transfer;
// 0 = BT.709/sRGB, 1 = Display P3, 2 = BT.2020
uniform int u_primaries;
// Peak content luminance in nits for HDR tone-mapping (e.g. 1000.0)
uniform float u_hdr_peak;
// 0 = Bilinear, 1 = 5-tap Catmull-Rom Bicubic luma scaling
uniform int u_hq_scale;
uniform vec2 u_tex_size;
// Video EQ: x=brightness [-0.5,0.5], y=contrast [0.5,1.5], z=saturation [0,2], w=gamma [0.5,2]
uniform vec4 u_eq;
// Unsharp-mask luma sharpening strength [0.0, 1.5]
uniform float u_sharpen;
// 0 = Off, 1 = Motion-adaptive vertical deinterlace
uniform int u_deinterlace;

// Visible sub-rectangle inside coded surface (for cropped Y-tiled DMA-BUF surfaces)
uniform vec2 u_uv_offset;
uniform vec2 u_uv_scale;
uniform vec2 u_uv_min_y;
uniform vec2 u_uv_max_y;
uniform vec2 u_uv_min_c;
uniform vec2 u_uv_max_c;

// Fast 5-tap hardware-bilinear Catmull-Rom bicubic filter (Jimenez / Pettineo)
float sample_luma_catmull_rom(sampler2D tex, vec2 uv, vec2 tex_size, vec2 mn, vec2 mx) {
    vec2 sample_pos = uv * tex_size;
    vec2 tex_pos1 = floor(sample_pos - 0.5) + 0.5;
    vec2 f = sample_pos - tex_pos1;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);

    vec2 w12 = w1 + w2;
    vec2 offset12 = w2 / max(w12, vec2(1e-5));

    vec2 inv = 1.0 / tex_size;
    vec2 tc0 = clamp((tex_pos1 - 1.0) * inv, mn, mx);
    vec2 tc3 = clamp((tex_pos1 + 2.0) * inv, mn, mx);
    vec2 tc12 = clamp((tex_pos1 + offset12) * inv, mn, mx);

    float s = 0.0;
    float wt = 0.0;
    float w;

    w = w12.x * w0.y;  s += texture(tex, vec2(tc12.x, tc0.y)).r * w;  wt += w;
    w = w0.x  * w12.y; s += texture(tex, vec2(tc0.x, tc12.y)).r * w;  wt += w;
    w = w12.x * w12.y; s += texture(tex, vec2(tc12.x, tc12.y)).r * w; wt += w;
    w = w3.x  * w12.y; s += texture(tex, vec2(tc3.x, tc12.y)).r * w;  wt += w;
    w = w12.x * w3.y;  s += texture(tex, vec2(tc12.x, tc3.y)).r * w;  wt += w;

    return clamp(s / max(wt, 1e-5), 0.0, 1.0);
}

vec3 pq_eotf(vec3 x) {
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 128.0;
    const float c3 = 2392.0 / 128.0;
    vec3 np = pow(clamp(x, 0.0, 1.0), vec3(1.0 / m2));
    vec3 num = max(np - c1, 0.0);
    vec3 den = max(c2 - c3 * np, 1e-6);
    // Normalize so 203 nits SDR reference white = 1.0
    return pow(num / den, vec3(1.0 / m1)) * (10000.0 / 203.0);
}

vec3 hlg_eotf(vec3 x) {
    vec3 v = clamp(x, 0.0, 1.0);
    vec3 low = (v * v) / 3.0;
    vec3 high = (exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
    vec3 lin = mix(low, high, step(vec3(0.5), v));
    float ys = max(dot(lin, vec3(0.2627, 0.6780, 0.0593)), 1e-6);
    return lin * pow(ys, 0.2) * (1000.0 / 203.0);
}

vec3 linear_to_srgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

void main() {
    vec2 base_uv = u_uv_offset + v_uv * u_uv_scale;
    vec2 uv_y = clamp(base_uv, u_uv_min_y, u_uv_max_y);
    vec2 uv_c = clamp(base_uv, u_uv_min_c, u_uv_max_c);

    float y_raw;
    float u_raw;
    float v_raw;

    if (u_format == 0 || u_format == 1) {
        y_raw = (u_hq_scale == 1)
            ? sample_luma_catmull_rom(u_tex_y, uv_y, u_tex_size, u_uv_min_y, u_uv_max_y)
            : texture(u_tex_y, uv_y).r;
        vec2 uv = texture(u_tex_u, uv_c).rg;
        u_raw = uv.r;
        v_raw = uv.g;
    } else {
        y_raw = (u_hq_scale == 1)
            ? sample_luma_catmull_rom(u_tex_y, uv_y, u_tex_size, u_uv_min_y, u_uv_max_y)
            : texture(u_tex_y, uv_y).r;
        u_raw = texture(u_tex_u, uv_c).r;
        v_raw = texture(u_tex_v, uv_c).r;
    }

    if (u_deinterlace == 1) {
        vec2 py = vec2(0.0, 1.0 / max(u_tex_size.y, 1.0));
        float y_up = texture(u_tex_y, clamp(uv_y - py, u_uv_min_y, u_uv_max_y)).r;
        float y_dn = texture(u_tex_y, clamp(uv_y + py, u_uv_min_y, u_uv_max_y)).r;
        float y_avg = 0.5 * (y_up + y_dn);
        float comb = abs(y_raw - y_avg);
        float slope = abs(y_up - y_dn);
        float blend = smoothstep(0.015, 0.10, comb - 0.30 * slope);
        y_raw = mix(y_raw, y_avg, blend);
        if (blend > 0.1) {
            vec2 pc = vec2(0.0, 2.0 / max(u_tex_size.y, 1.0));
            if (u_format == 0 || u_format == 1) {
                vec2 uv_up = texture(u_tex_u, clamp(uv_c - pc, u_uv_min_c, u_uv_max_c)).rg;
                vec2 uv_dn = texture(u_tex_u, clamp(uv_c + pc, u_uv_min_c, u_uv_max_c)).rg;
                vec2 uv_avg = 0.5 * (uv_up + uv_dn);
                u_raw = mix(u_raw, uv_avg.r, blend * 0.75);
                v_raw = mix(v_raw, uv_avg.g, blend * 0.75);
            } else {
                float u_avg = 0.5 * (texture(u_tex_u, clamp(uv_c - pc, u_uv_min_c, u_uv_max_c)).r
                    + texture(u_tex_u, clamp(uv_c + pc, u_uv_min_c, u_uv_max_c)).r);
                float v_avg = 0.5 * (texture(u_tex_v, clamp(uv_c - pc, u_uv_min_c, u_uv_max_c)).r
                    + texture(u_tex_v, clamp(uv_c + pc, u_uv_min_c, u_uv_max_c)).r);
                u_raw = mix(u_raw, u_avg, blend * 0.75);
                v_raw = mix(v_raw, v_avg, blend * 0.75);
            }
        }
    }

    if (u_sharpen > 0.001) {
        vec2 px = 1.0 / max(u_tex_size, vec2(1.0));
        float n = texture(u_tex_y, clamp(uv_y + vec2(0.0, -px.y), u_uv_min_y, u_uv_max_y)).r;
        float s = texture(u_tex_y, clamp(uv_y + vec2(0.0,  px.y), u_uv_min_y, u_uv_max_y)).r;
        float w = texture(u_tex_y, clamp(uv_y + vec2(-px.x, 0.0), u_uv_min_y, u_uv_max_y)).r;
        float e = texture(u_tex_y, clamp(uv_y + vec2( px.x, 0.0), u_uv_min_y, u_uv_max_y)).r;
        float blur = 0.25 * (n + s + w + e);
        y_raw = clamp(y_raw + u_sharpen * (y_raw - blur), 0.0, 1.0);
    }

    float y;
    float u;
    float v;
    if (u_full_range == 1) {
        y = y_raw;
        u = u_raw - 128.0 / 255.0;
        v = v_raw - 128.0 / 255.0;
    } else {
        y = (y_raw - 16.0 / 255.0) * (255.0 / 219.0);
        u = (u_raw - 128.0 / 255.0) * (255.0 / 224.0);
        v = (v_raw - 128.0 / 255.0) * (255.0 / 224.0);
    }

    vec3 rgb;
    if (u_matrix == 2) {
        // BT.2020 NCL
        rgb.r = y + 1.4746 * v;
        rgb.g = y - 0.164553 * u - 0.571353 * v;
        rgb.b = y + 1.8814 * u;
    } else if (u_matrix == 1) {
        // BT.709
        rgb.r = y + 1.5748 * v;
        rgb.g = y - 0.187324 * u - 0.468124 * v;
        rgb.b = y + 1.8556 * u;
    } else {
        // BT.601
        rgb.r = y + 1.402 * v;
        rgb.g = y - 0.344136 * u - 0.714136 * v;
        rgb.b = y + 1.772 * u;
    }

    if (u_transfer != 0) {
        vec3 lin = (u_transfer == 1) ? pq_eotf(rgb) : hlg_eotf(rgb);

        // Gamut conversion to linear BT.709
        if (u_primaries == 2) {
            const mat3 bt2020_to_709 = mat3(
                 1.6604910, -0.1245505, -0.0181508,
                -0.5876411,  1.1328999, -0.1005789,
                -0.0728499, -0.0083494,  1.1187297
            );
            lin = bt2020_to_709 * lin;
        } else if (u_primaries == 1) {
            const mat3 p3_to_709 = mat3(
                 1.2249401, -0.0420569, -0.0196376,
                -0.2249401,  1.0420569, -0.0786361,
                 0.0000000,  0.0000000,  1.0982737
            );
            lin = p3_to_709 * lin;
        }
        lin = max(lin, vec3(0.0));

        // Luminance-preserving extended Reinhard HDR -> SDR tone-mapping
        float lum = max(dot(lin, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
        float w_peak = max(u_hdr_peak / 203.0, 2.0);
        float lum_out = lum * (1.0 + lum / (w_peak * w_peak)) / (1.0 + lum);
        lin *= (lum_out / lum);
        rgb = linear_to_srgb(lin);
    } else {
        rgb = clamp(rgb, 0.0, 1.0);
    }

    if (any(notEqual(u_eq, vec4(0.0, 1.0, 1.0, 1.0)))) {
        rgb = (rgb - 0.5) * u_eq.y + 0.5 + u_eq.x;
        float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
        rgb = mix(vec3(luma), rgb, u_eq.z);
        rgb = pow(clamp(rgb, 0.0, 1.0), vec3(1.0 / max(u_eq.w, 0.1)));
    }

    frag_color = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}
"#;

// ============================================================================
// Linux EGL DMA-BUF runtime bindings (zero external crates)
// ============================================================================

#[cfg(target_os = "linux")]
mod egl_dmabuf {
    use super::*;

    const EGL_EXTENSIONS: c_int = 0x3055;
    const EGL_NONE: c_int = 0x3038;
    const EGL_HEIGHT: c_int = 0x3056;
    const EGL_WIDTH: c_int = 0x3057;
    const EGL_LINUX_DMA_BUF_EXT: u32 = 0x3270;
    const EGL_LINUX_DRM_FOURCC_EXT: c_int = 0x3271;
    const EGL_DMA_BUF_PLANE0_FD_EXT: c_int = 0x3272;
    const EGL_DMA_BUF_PLANE0_OFFSET_EXT: c_int = 0x3273;
    const EGL_DMA_BUF_PLANE0_PITCH_EXT: c_int = 0x3274;
    const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: c_int = 0x3443;
    const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: c_int = 0x3444;

    const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
        (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
    }

    pub const DRM_FORMAT_R8: u32 = fourcc(b'R', b'8', b' ', b' ');
    pub const DRM_FORMAT_GR88: u32 = fourcc(b'G', b'R', b'8', b'8');
    pub const DRM_FORMAT_R16: u32 = fourcc(b'R', b'1', b'6', b' ');
    pub const DRM_FORMAT_GR1616: u32 = fourcc(b'G', b'R', b'3', b'2');

    type EglGetCurrentDisplayFn = unsafe extern "C" fn() -> *mut c_void;
    type EglQueryStringFn = unsafe extern "C" fn(*mut c_void, c_int) -> *const c_char;
    type EglGetProcAddressFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type EglCreateImageKhrFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *mut c_void,
        *const c_int,
    ) -> *mut c_void;
    type EglDestroyImageKhrFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
    type GlEglImageTargetTexture2dOesFn = unsafe extern "C" fn(u32, *mut c_void);

    pub struct EglDmabuf {
        _lib: *mut c_void,
        display: *mut c_void,
        create_image: EglCreateImageKhrFn,
        destroy_image: EglDestroyImageKhrFn,
        image_target_tex2d: GlEglImageTargetTexture2dOesFn,
    }

    // Accessed strictly on the single eframe GL thread via Mutex.
    unsafe impl Send for EglDmabuf {}

    impl EglDmabuf {
        pub fn probe() -> Option<Self> {
            unsafe {
                let lib = libc::dlopen(c"libEGL.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
                if lib.is_null() {
                    return None;
                }
                let get_dpy_sym = libc::dlsym(lib, c"eglGetCurrentDisplay".as_ptr());
                let query_str_sym = libc::dlsym(lib, c"eglQueryString".as_ptr());
                let get_proc_sym = libc::dlsym(lib, c"eglGetProcAddress".as_ptr());
                if get_dpy_sym.is_null() || query_str_sym.is_null() || get_proc_sym.is_null() {
                    libc::dlclose(lib);
                    return None;
                }

                let get_dpy: EglGetCurrentDisplayFn = std::mem::transmute(get_dpy_sym);
                let query_str: EglQueryStringFn = std::mem::transmute(query_str_sym);
                let get_proc: EglGetProcAddressFn = std::mem::transmute(get_proc_sym);

                let display = get_dpy();
                if display.is_null() {
                    libc::dlclose(lib);
                    return None;
                }

                let ext_ptr = query_str(display, EGL_EXTENSIONS);
                if ext_ptr.is_null() {
                    libc::dlclose(lib);
                    return None;
                }
                let exts = CStr::from_ptr(ext_ptr).to_string_lossy();
                if !exts.contains("EGL_EXT_image_dma_buf_import_modifiers") {
                    log::info!("EGL lacks EGL_EXT_image_dma_buf_import_modifiers; using upload path");
                    libc::dlclose(lib);
                    return None;
                }

                let create_sym = get_proc(c"eglCreateImageKHR".as_ptr());
                let destroy_sym = get_proc(c"eglDestroyImageKHR".as_ptr());
                let target_sym = get_proc(c"glEGLImageTargetTexture2DOES".as_ptr());
                if create_sym.is_null() || destroy_sym.is_null() || target_sym.is_null() {
                    libc::dlclose(lib);
                    return None;
                }

                log::info!("Zero-copy EGL DMA-BUF import enabled");
                Some(Self {
                    _lib: lib,
                    display,
                    create_image: std::mem::transmute(create_sym),
                    destroy_image: std::mem::transmute(destroy_sym),
                    image_target_tex2d: std::mem::transmute(target_sym),
                })
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub unsafe fn create_plane_image(
            &self,
            fd: c_int,
            width: u32,
            height: u32,
            drm_fourcc: u32,
            offset: u32,
            pitch: u32,
            modifier: u64,
        ) -> Option<*mut c_void> {
            let mod_lo = (modifier & 0xFFFF_FFFF) as u32 as c_int;
            let mod_hi = (modifier >> 32) as u32 as c_int;
            let attribs: [c_int; 17] = [
                EGL_WIDTH,
                width as c_int,
                EGL_HEIGHT,
                height as c_int,
                EGL_LINUX_DRM_FOURCC_EXT,
                drm_fourcc as c_int,
                EGL_DMA_BUF_PLANE0_FD_EXT,
                fd,
                EGL_DMA_BUF_PLANE0_OFFSET_EXT,
                offset as c_int,
                EGL_DMA_BUF_PLANE0_PITCH_EXT,
                pitch as c_int,
                EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
                mod_lo,
                EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
                mod_hi,
                EGL_NONE,
            ];
            let img = unsafe {
                (self.create_image)(
                    self.display,
                    std::ptr::null_mut(),
                    EGL_LINUX_DMA_BUF_EXT,
                    std::ptr::null_mut(),
                    attribs.as_ptr(),
                )
            };
            if img.is_null() { None } else { Some(img) }
        }

        pub unsafe fn bind_image_to_tex2d(&self, gl: &glow::Context, tex: glow::Texture, img: *mut c_void) {
            unsafe {
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                (self.image_target_tex2d)(glow::TEXTURE_2D, img);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
        }

        pub unsafe fn destroy_image(&self, img: *mut c_void) {
            if !img.is_null() {
                unsafe {
                    (self.destroy_image)(self.display, img);
                }
            }
        }
    }

    impl Drop for EglDmabuf {
        fn drop(&mut self) {
            if !self._lib.is_null() {
                unsafe {
                    libc::dlclose(self._lib);
                }
            }
        }
    }

    pub struct CachedDmabuf {
        pub img_y: *mut c_void,
        pub img_u: *mut c_void,
        pub tex_y: glow::Texture,
        pub tex_u: glow::Texture,
        pub coded_w: u32,
        pub coded_h: u32,
        pub pitch: u32,
        pub chroma_offset: u32,
        pub fmt: PixelFormat,
        pub last_gen: u64,
    }

    unsafe impl Send for CachedDmabuf {}

    pub struct OneshotDmabuf {
        pub img_y: *mut c_void,
        pub img_u: *mut c_void,
        pub tex_y: glow::Texture,
        pub tex_u: glow::Texture,
    }

    unsafe impl Send for OneshotDmabuf {}
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoEq {
    /// Brightness offset in `[-0.5, 0.5]` (0.0 = neutral)
    pub brightness: f32,
    /// Contrast multiplier in `[0.5, 1.5]` (1.0 = neutral)
    pub contrast: f32,
    /// Saturation multiplier in `[0.0, 2.0]` (1.0 = neutral)
    pub saturation: f32,
    /// Gamma exponent in `[0.5, 2.0]` (1.0 = neutral)
    pub gamma: f32,
    /// Unsharp-mask luma sharpening strength in `[0.0, 1.5]` (0.0 = off)
    pub sharpen: f32,
}

impl Default for VideoEq {
    fn default() -> Self {
        Self {
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            gamma: 1.0,
            sharpen: 0.0,
        }
    }
}

impl VideoEq {
    pub fn is_neutral(self) -> bool {
        self.brightness.abs() < 0.005
            && (self.contrast - 1.0).abs() < 0.005
            && (self.saturation - 1.0).abs() < 0.005
            && (self.gamma - 1.0).abs() < 0.005
            && self.sharpen.abs() < 0.005
    }
}

pub struct VideoGlRenderer {
    program: glow::Program,
    vao: glow::VertexArray,
    // CPU upload textures
    tex_y: glow::Texture,
    tex_u: glow::Texture,
    tex_v: glow::Texture,
    // Currently active textures to sample in paint()
    active_tex_y: glow::Texture,
    active_tex_u: glow::Texture,
    active_tex_v: glow::Texture,

    u_tex_y: Option<glow::UniformLocation>,
    u_tex_u: Option<glow::UniformLocation>,
    u_tex_v: Option<glow::UniformLocation>,
    u_format: Option<glow::UniformLocation>,
    u_matrix: Option<glow::UniformLocation>,
    u_full_range: Option<glow::UniformLocation>,
    u_transfer: Option<glow::UniformLocation>,
    u_primaries: Option<glow::UniformLocation>,
    u_hdr_peak: Option<glow::UniformLocation>,
    u_hq_scale: Option<glow::UniformLocation>,
    u_tex_size: Option<glow::UniformLocation>,
    u_eq: Option<glow::UniformLocation>,
    u_sharpen: Option<glow::UniformLocation>,
    u_deinterlace: Option<glow::UniformLocation>,
    u_rotation: Option<glow::UniformLocation>,
    u_uv_offset: Option<glow::UniformLocation>,
    u_uv_scale: Option<glow::UniformLocation>,
    u_uv_min_y: Option<glow::UniformLocation>,
    u_uv_max_y: Option<glow::UniformLocation>,
    u_uv_min_c: Option<glow::UniformLocation>,
    u_uv_max_c: Option<glow::UniformLocation>,

    uv_offset: [f32; 2],
    uv_scale: [f32; 2],
    uv_min_y: [f32; 2],
    uv_max_y: [f32; 2],
    uv_min_c: [f32; 2],
    uv_max_c: [f32; 2],
    tex_size: [f32; 2],

    last_generation: u64,
    alloc_w: u32,
    alloc_h: u32,
    alloc_fmt: Option<PixelFormat>,
    frame_h: u32,
    color: ColorInfo,
    has_frame: bool,

    #[cfg(target_os = "linux")]
    egl: Option<egl_dmabuf::EglDmabuf>,
    #[cfg(target_os = "linux")]
    dmabuf_cache: HashMap<u64, egl_dmabuf::CachedDmabuf>,
    #[cfg(target_os = "linux")]
    oneshot: Option<egl_dmabuf::OneshotDmabuf>,
    #[cfg(target_os = "linux")]
    dmabuf_failed_once: bool,
    /// Keeps current + previous zero-copy VideoFrame alive for 1 extra frame so RCS0 finishes
    /// sampling a pooled BO before VCS0 can reuse it.
    held_frames: [Option<Arc<VideoFrame>>; 2],
    held_slot: usize,
}

impl VideoGlRenderer {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let program = gl.create_program()?;
            let vert = compile_shader(gl, glow::VERTEX_SHADER, VERT_SRC)?;
            let frag = compile_shader(gl, glow::FRAGMENT_SHADER, FRAG_SRC)?;
            gl.attach_shader(program, vert);
            gl.attach_shader(program, frag);
            gl.link_program(program);
            if !gl.get_program_link_status(program) {
                let log = gl.get_program_info_log(program);
                gl.delete_shader(vert);
                gl.delete_shader(frag);
                gl.delete_program(program);
                return Err(format!("YUV shader link error: {log}"));
            }
            gl.detach_shader(program, vert);
            gl.detach_shader(program, frag);
            gl.delete_shader(vert);
            gl.delete_shader(frag);

            let vao = gl.create_vertex_array()?;
            let tex_y = create_plane_texture(gl)?;
            let tex_u = create_plane_texture(gl)?;
            let tex_v = create_plane_texture(gl)?;

            let u_tex_y = gl.get_uniform_location(program, "u_tex_y");
            let u_tex_u = gl.get_uniform_location(program, "u_tex_u");
            let u_tex_v = gl.get_uniform_location(program, "u_tex_v");
            let u_format = gl.get_uniform_location(program, "u_format");
            let u_matrix = gl.get_uniform_location(program, "u_matrix");
            let u_full_range = gl.get_uniform_location(program, "u_full_range");
            let u_transfer = gl.get_uniform_location(program, "u_transfer");
            let u_primaries = gl.get_uniform_location(program, "u_primaries");
            let u_hdr_peak = gl.get_uniform_location(program, "u_hdr_peak");
            let u_hq_scale = gl.get_uniform_location(program, "u_hq_scale");
            let u_tex_size = gl.get_uniform_location(program, "u_tex_size");
            let u_eq = gl.get_uniform_location(program, "u_eq");
            let u_sharpen = gl.get_uniform_location(program, "u_sharpen");
            let u_deinterlace = gl.get_uniform_location(program, "u_deinterlace");
            let u_rotation = gl.get_uniform_location(program, "u_rotation");
            let u_uv_offset = gl.get_uniform_location(program, "u_uv_offset");
            let u_uv_scale = gl.get_uniform_location(program, "u_uv_scale");
            let u_uv_min_y = gl.get_uniform_location(program, "u_uv_min_y");
            let u_uv_max_y = gl.get_uniform_location(program, "u_uv_max_y");
            let u_uv_min_c = gl.get_uniform_location(program, "u_uv_min_c");
            let u_uv_max_c = gl.get_uniform_location(program, "u_uv_max_c");

            #[cfg(target_os = "linux")]
            let egl = egl_dmabuf::EglDmabuf::probe();
            #[cfg(target_os = "linux")]
            let oneshot = if egl.is_some() {
                Some(egl_dmabuf::OneshotDmabuf {
                    img_y: std::ptr::null_mut(),
                    img_u: std::ptr::null_mut(),
                    tex_y: create_plane_texture(gl)?,
                    tex_u: create_plane_texture(gl)?,
                })
            } else {
                None
            };

            Ok(Self {
                program,
                vao,
                tex_y,
                tex_u,
                tex_v,
                active_tex_y: tex_y,
                active_tex_u: tex_u,
                active_tex_v: tex_v,
                u_tex_y,
                u_tex_u,
                u_tex_v,
                u_format,
                u_matrix,
                u_full_range,
                u_transfer,
                u_primaries,
                u_hdr_peak,
                u_hq_scale,
                u_tex_size,
                u_eq,
                u_sharpen,
                u_deinterlace,
                u_rotation,
                u_uv_offset,
                u_uv_scale,
                u_uv_min_y,
                u_uv_max_y,
                u_uv_min_c,
                u_uv_max_c,
                uv_offset: [0.0, 0.0],
                uv_scale: [1.0, 1.0],
                uv_min_y: [0.0, 0.0],
                uv_max_y: [1.0, 1.0],
                uv_min_c: [0.0, 0.0],
                uv_max_c: [1.0, 1.0],
                tex_size: [1.0, 1.0],
                last_generation: 0,
                alloc_w: 0,
                alloc_h: 0,
                alloc_fmt: None,
                frame_h: 0,
                color: ColorInfo::default(),
                has_frame: false,
                #[cfg(target_os = "linux")]
                egl,
                #[cfg(target_os = "linux")]
                dmabuf_cache: HashMap::new(),
                #[cfg(target_os = "linux")]
                oneshot,
                #[cfg(target_os = "linux")]
                dmabuf_failed_once: false,
                held_frames: [None, None],
                held_slot: 0,
            })
        }
    }

    /// True if zero-copy EGL DMA-BUF texture import is supported by the active GL context.
    pub fn supports_dmabuf(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.egl.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    fn set_uv_crop(&mut self, coded_w: u32, coded_h: u32, crop_x: u32, crop_y: u32, vis_w: u32, vis_h: u32) {
        let cw = coded_w.max(1) as f32;
        let ch = coded_h.max(1) as f32;
        let cx = crop_x as f32;
        let cy = crop_y as f32;
        let vw = vis_w.max(1) as f32;
        let vh = vis_h.max(1) as f32;

        self.tex_size = [cw, ch];
        self.uv_offset = [cx / cw, cy / ch];
        self.uv_scale = [vw / cw, vh / ch];
        self.uv_min_y = [(cx + 0.5) / cw, (cy + 0.5) / ch];
        self.uv_max_y = [(cx + vw - 0.5) / cw, (cy + vh - 0.5) / ch];
        self.uv_min_c = [(cx + 1.0) / cw, (cy + 1.0) / ch];
        self.uv_max_c = [(cx + vw - 1.0) / cw, (cy + vh - 1.0) / ch];
    }

    #[cfg(target_os = "linux")]
    fn import_dmabuf(
        &mut self,
        gl: &glow::Context,
        frame: &Arc<VideoFrame>,
        dmabuf: &DmabufSurface,
        generation: u64,
    ) -> bool {
        let Some(ref egl) = self.egl else {
            return false;
        };
        let (fourcc_y, fourcc_u) = match frame.format {
            PixelFormat::Nv12 => (egl_dmabuf::DRM_FORMAT_R8, egl_dmabuf::DRM_FORMAT_GR88),
            PixelFormat::P010 => (egl_dmabuf::DRM_FORMAT_R16, egl_dmabuf::DRM_FORMAT_GR1616),
            PixelFormat::I420 => return false,
        };
        let fd = dmabuf.fd.as_raw_fd();
        let cw = dmabuf.coded_width;
        let ch = dmabuf.coded_height;
        let uv_w = cw / 2;
        let uv_h = ch / 2;
        if cw == 0 || ch == 0 || uv_w == 0 || uv_h == 0 {
            return false;
        }

        if dmabuf.surface_id != 0 {
            // Fast path: pooled surface with cached EGLImage + GL_TEXTURE_2D pair
            let cache_hit = self.dmabuf_cache.get(&dmabuf.surface_id).is_some_and(|e| {
                e.coded_w == cw
                    && e.coded_h == ch
                    && e.pitch == dmabuf.pitch
                    && e.chroma_offset == dmabuf.chroma_offset
                    && e.fmt == frame.format
            });
            if !cache_hit {
                if let Some(old) = self.dmabuf_cache.remove(&dmabuf.surface_id) {
                    unsafe {
                        egl.destroy_image(old.img_y);
                        egl.destroy_image(old.img_u);
                        gl.delete_texture(old.tex_y);
                        gl.delete_texture(old.tex_u);
                    }
                }
                // Evict oldest entry if cache grows beyond 32 surfaces (e.g. after switching files)
                if self.dmabuf_cache.len() >= 32 {
                    if let Some((&oldest_id, _)) =
                        self.dmabuf_cache.iter().min_by_key(|(_, e)| e.last_gen)
                    {
                        if let Some(old) = self.dmabuf_cache.remove(&oldest_id) {
                            unsafe {
                                egl.destroy_image(old.img_y);
                                egl.destroy_image(old.img_u);
                                gl.delete_texture(old.tex_y);
                                gl.delete_texture(old.tex_u);
                            }
                        }
                    }
                }

                let (img_y, img_u) = unsafe {
                    let y = egl.create_plane_image(
                        fd,
                        cw,
                        ch,
                        fourcc_y,
                        0,
                        dmabuf.pitch,
                        dmabuf.modifier,
                    );
                    let u = egl.create_plane_image(
                        fd,
                        uv_w,
                        uv_h,
                        fourcc_u,
                        dmabuf.chroma_offset,
                        dmabuf.pitch,
                        dmabuf.modifier,
                    );
                    (y, u)
                };
                let (Some(img_y), Some(img_u)) = (img_y, img_u) else {
                    unsafe {
                        if let Some(y) = img_y {
                            egl.destroy_image(y);
                        }
                        if let Some(u) = img_u {
                            egl.destroy_image(u);
                        }
                    }
                    if !self.dmabuf_failed_once {
                        log::warn!("eglCreateImageKHR failed for pooled DMA-BUF surface");
                        self.dmabuf_failed_once = true;
                    }
                    return false;
                };
                let (Ok(tex_y), Ok(tex_u)) = (unsafe { create_plane_texture(gl) }, unsafe {
                    create_plane_texture(gl)
                }) else {
                    unsafe {
                        egl.destroy_image(img_y);
                        egl.destroy_image(img_u);
                    }
                    return false;
                };
                unsafe {
                    egl.bind_image_to_tex2d(gl, tex_y, img_y);
                    egl.bind_image_to_tex2d(gl, tex_u, img_u);
                }
                self.dmabuf_cache.insert(
                    dmabuf.surface_id,
                    egl_dmabuf::CachedDmabuf {
                        img_y,
                        img_u,
                        tex_y,
                        tex_u,
                        coded_w: cw,
                        coded_h: ch,
                        pitch: dmabuf.pitch,
                        chroma_offset: dmabuf.chroma_offset,
                        fmt: frame.format,
                        last_gen: generation,
                    },
                );
            }
            let entry = self.dmabuf_cache.get_mut(&dmabuf.surface_id).unwrap();
            entry.last_gen = generation;
            self.active_tex_y = entry.tex_y;
            self.active_tex_u = entry.tex_u;
            self.active_tex_v = self.tex_v;
        } else {
            // One-shot DMA-BUF (e.g. HEVC): import into dedicated textures and release previous EGLImage
            let Some(ref mut os) = self.oneshot else {
                return false;
            };
            let (img_y, img_u) = unsafe {
                let y = egl.create_plane_image(
                    fd,
                    cw,
                    ch,
                    fourcc_y,
                    0,
                    dmabuf.pitch,
                    dmabuf.modifier,
                );
                let u = egl.create_plane_image(
                    fd,
                    uv_w,
                    uv_h,
                    fourcc_u,
                    dmabuf.chroma_offset,
                    dmabuf.pitch,
                    dmabuf.modifier,
                );
                (y, u)
            };
            let (Some(img_y), Some(img_u)) = (img_y, img_u) else {
                unsafe {
                    if let Some(y) = img_y {
                        egl.destroy_image(y);
                    }
                    if let Some(u) = img_u {
                        egl.destroy_image(u);
                    }
                }
                if !self.dmabuf_failed_once {
                    log::warn!("eglCreateImageKHR failed for one-shot DMA-BUF surface");
                    self.dmabuf_failed_once = true;
                }
                return false;
            };
            unsafe {
                egl.bind_image_to_tex2d(gl, os.tex_y, img_y);
                egl.bind_image_to_tex2d(gl, os.tex_u, img_u);
                egl.destroy_image(os.img_y);
                egl.destroy_image(os.img_u);
            }
            os.img_y = img_y;
            os.img_u = img_u;
            self.active_tex_y = os.tex_y;
            self.active_tex_u = os.tex_u;
            self.active_tex_v = self.tex_v;
        }

        // Hold this frame + previous frame so VCS0 never overwrites a pooled BO while RCS0 draws
        self.held_frames[self.held_slot] = Some(Arc::clone(frame));
        self.held_slot ^= 1;

        self.set_uv_crop(cw, ch, dmabuf.crop_x, dmabuf.crop_y, frame.width, frame.height);
        self.alloc_fmt = Some(frame.format);
        self.frame_h = frame.height;
        self.last_generation = generation;
        self.has_frame = true;
        true
    }

    pub fn upload_if_needed(
        &mut self,
        gl: &glow::Context,
        frame: &Arc<VideoFrame>,
        color: ColorInfo,
        generation: u64,
    ) {
        self.color = color;
        if self.has_frame && self.last_generation == generation {
            return;
        }

        #[cfg(target_os = "linux")]
        if let Some(ref dmabuf) = frame.dmabuf {
            if self.import_dmabuf(gl, frame, dmabuf, generation) {
                return;
            }
        }

        let w = frame.width as i32;
        let h = frame.height as i32;
        if w <= 0 || h <= 0 {
            return;
        }
        let cw = (frame.width.div_ceil(2)) as i32;
        let ch = (frame.height.div_ceil(2)) as i32;
        let realloc = self.alloc_w != frame.width
            || self.alloc_h != frame.height
            || self.alloc_fmt != Some(frame.format);

        unsafe {
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);

            match frame.format {
                PixelFormat::Nv12 => {
                    let y_len = (w * h) as usize;
                    let uv_len = (cw * ch * 2) as usize;
                    if frame.data.len() < frame.u_offset + uv_len || frame.data.len() < y_len {
                        return;
                    }
                    let y_slice = &frame.data[..y_len];
                    let uv_slice = &frame.data[frame.u_offset..frame.u_offset + uv_len];

                    upload_2d(
                        gl,
                        self.tex_y,
                        realloc,
                        glow::R8 as i32,
                        w,
                        h,
                        glow::RED,
                        glow::UNSIGNED_BYTE,
                        y_slice,
                    );
                    upload_2d(
                        gl,
                        self.tex_u,
                        realloc,
                        glow::RG8 as i32,
                        cw,
                        ch,
                        glow::RG,
                        glow::UNSIGNED_BYTE,
                        uv_slice,
                    );
                }
                PixelFormat::P010 => {
                    let y_len = (w * h * 2) as usize;
                    let uv_len = (cw * ch * 4) as usize;
                    if frame.data.len() < frame.u_offset + uv_len || frame.data.len() < y_len {
                        return;
                    }
                    let y_slice = &frame.data[..y_len];
                    let uv_slice = &frame.data[frame.u_offset..frame.u_offset + uv_len];

                    upload_2d(
                        gl,
                        self.tex_y,
                        realloc,
                        glow::R16 as i32,
                        w,
                        h,
                        glow::RED,
                        glow::UNSIGNED_SHORT,
                        y_slice,
                    );
                    upload_2d(
                        gl,
                        self.tex_u,
                        realloc,
                        glow::RG16 as i32,
                        cw,
                        ch,
                        glow::RG,
                        glow::UNSIGNED_SHORT,
                        uv_slice,
                    );
                }
                PixelFormat::I420 => {
                    let y_len = (w * h) as usize;
                    let c_len = (cw * ch) as usize;
                    if frame.data.len() < frame.v_offset + c_len || frame.data.len() < y_len {
                        return;
                    }
                    let y_slice = &frame.data[..y_len];
                    let u_slice = &frame.data[frame.u_offset..frame.u_offset + c_len];
                    let v_slice = &frame.data[frame.v_offset..frame.v_offset + c_len];

                    upload_2d(
                        gl,
                        self.tex_y,
                        realloc,
                        glow::R8 as i32,
                        w,
                        h,
                        glow::RED,
                        glow::UNSIGNED_BYTE,
                        y_slice,
                    );
                    upload_2d(
                        gl,
                        self.tex_u,
                        realloc,
                        glow::R8 as i32,
                        cw,
                        ch,
                        glow::RED,
                        glow::UNSIGNED_BYTE,
                        u_slice,
                    );
                    upload_2d(
                        gl,
                        self.tex_v,
                        realloc,
                        glow::R8 as i32,
                        cw,
                        ch,
                        glow::RED,
                        glow::UNSIGNED_BYTE,
                        v_slice,
                    );
                }
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
        }

        self.active_tex_y = self.tex_y;
        self.active_tex_u = self.tex_u;
        self.active_tex_v = self.tex_v;
        self.set_uv_crop(frame.width, frame.height, 0, 0, frame.width, frame.height);
        self.alloc_w = frame.width;
        self.alloc_h = frame.height;
        self.frame_h = frame.height;
        self.alloc_fmt = Some(frame.format);
        self.last_generation = generation;
        self.has_frame = true;
    }

    pub fn paint(
        &self,
        gl: &glow::Context,
        hq_scale: bool,
        rotation_deg: u16,
        eq: VideoEq,
        deinterlace: bool,
    ) {
        if !self.has_frame {
            return;
        }
        let fmt_id = match self.alloc_fmt {
            Some(PixelFormat::Nv12) => 0,
            Some(PixelFormat::P010) => 1,
            Some(PixelFormat::I420) => 2,
            None => return,
        };
        let rot_id = ((rotation_deg / 90) % 4) as i32;

        unsafe {
            gl.use_program(Some(self.program));
            gl.uniform_1_i32(self.u_format.as_ref(), fmt_id);
            let matrix_id = match self.color.matrix {
                ColorMatrix::Bt2020 => 2,
                ColorMatrix::Bt709 => 1,
                ColorMatrix::Bt601 => 0,
                ColorMatrix::Auto => {
                    if self.color.is_hdr() {
                        2
                    } else if self.frame_h >= 720 {
                        1
                    } else {
                        0
                    }
                }
            };
            let transfer_id = match self.color.transfer {
                ColorTransfer::Sdr => 0,
                ColorTransfer::Pq => 1,
                ColorTransfer::Hlg => 2,
            };
            let primaries_id = match self.color.primaries {
                ColorPrimaries::Bt2020 => 2,
                ColorPrimaries::DisplayP3 => 1,
                ColorPrimaries::Bt709 => 0,
                ColorPrimaries::Auto => {
                    if self.color.is_hdr() {
                        2
                    } else {
                        0
                    }
                }
            };
            let peak_nits = if self.color.max_cll >= 300 {
                self.color.max_cll as f32
            } else {
                1000.0
            };
            gl.uniform_1_i32(self.u_matrix.as_ref(), matrix_id);
            gl.uniform_1_i32(self.u_full_range.as_ref(), i32::from(self.color.full_range));
            gl.uniform_1_i32(self.u_transfer.as_ref(), transfer_id);
            gl.uniform_1_i32(self.u_primaries.as_ref(), primaries_id);
            gl.uniform_1_f32(self.u_hdr_peak.as_ref(), peak_nits);
            gl.uniform_1_i32(self.u_hq_scale.as_ref(), i32::from(hq_scale));
            gl.uniform_2_f32(self.u_tex_size.as_ref(), self.tex_size[0], self.tex_size[1]);
            gl.uniform_4_f32(
                self.u_eq.as_ref(),
                eq.brightness,
                eq.contrast,
                eq.saturation,
                eq.gamma,
            );
            gl.uniform_1_f32(self.u_sharpen.as_ref(), eq.sharpen);
            gl.uniform_1_i32(self.u_deinterlace.as_ref(), i32::from(deinterlace));
            gl.uniform_1_i32(self.u_rotation.as_ref(), rot_id);
            gl.uniform_2_f32(self.u_uv_offset.as_ref(), self.uv_offset[0], self.uv_offset[1]);
            gl.uniform_2_f32(self.u_uv_scale.as_ref(), self.uv_scale[0], self.uv_scale[1]);
            gl.uniform_2_f32(self.u_uv_min_y.as_ref(), self.uv_min_y[0], self.uv_min_y[1]);
            gl.uniform_2_f32(self.u_uv_max_y.as_ref(), self.uv_max_y[0], self.uv_max_y[1]);
            gl.uniform_2_f32(self.u_uv_min_c.as_ref(), self.uv_min_c[0], self.uv_min_c[1]);
            gl.uniform_2_f32(self.u_uv_max_c.as_ref(), self.uv_max_c[0], self.uv_max_c[1]);

            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.active_tex_y));
            gl.uniform_1_i32(self.u_tex_y.as_ref(), 0);

            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.active_tex_u));
            gl.uniform_1_i32(self.u_tex_u.as_ref(), 1);

            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.active_tex_v));
            gl.uniform_1_i32(self.u_tex_v.as_ref(), 2);

            gl.bind_vertex_array(Some(self.vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.bind_vertex_array(None);

            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.use_program(None);
        }
    }

    pub fn destroy(&mut self, gl: &glow::Context) {
        self.held_frames = [None, None];
        #[cfg(target_os = "linux")]
        if let Some(ref egl) = self.egl {
            for (_, entry) in self.dmabuf_cache.drain() {
                unsafe {
                    egl.destroy_image(entry.img_y);
                    egl.destroy_image(entry.img_u);
                    gl.delete_texture(entry.tex_y);
                    gl.delete_texture(entry.tex_u);
                }
            }
            if let Some(os) = self.oneshot.take() {
                unsafe {
                    egl.destroy_image(os.img_y);
                    egl.destroy_image(os.img_u);
                    gl.delete_texture(os.tex_y);
                    gl.delete_texture(os.tex_u);
                }
            }
        }
        unsafe {
            gl.delete_texture(self.tex_y);
            gl.delete_texture(self.tex_u);
            gl.delete_texture(self.tex_v);
            gl.delete_vertex_array(self.vao);
            gl.delete_program(self.program);
        }
    }
}

unsafe fn compile_shader(
    gl: &glow::Context,
    shader_type: u32,
    src: &str,
) -> Result<glow::Shader, String> {
    unsafe {
        let shader = gl.create_shader(shader_type)?;
        gl.shader_source(shader, src);
        gl.compile_shader(shader);
        if !gl.get_shader_compile_status(shader) {
            let log = gl.get_shader_info_log(shader);
            gl.delete_shader(shader);
            return Err(format!("shader compile failed: {log}"));
        }
        Ok(shader)
    }
}

unsafe fn create_plane_texture(gl: &glow::Context) -> Result<glow::Texture, String> {
    unsafe {
        let tex = gl.create_texture()?;
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_S,
            glow::CLAMP_TO_EDGE as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_T,
            glow::CLAMP_TO_EDGE as i32,
        );
        gl.bind_texture(glow::TEXTURE_2D, None);
        Ok(tex)
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn upload_2d(
    gl: &glow::Context,
    tex: glow::Texture,
    realloc: bool,
    internal_format: i32,
    w: i32,
    h: i32,
    format: u32,
    ty: u32,
    pixels: &[u8],
) {
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        if realloc {
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                internal_format,
                w,
                h,
                0,
                format,
                ty,
                glow::PixelUnpackData::Slice(Some(pixels)),
            );
        } else {
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                w,
                h,
                format,
                ty,
                glow::PixelUnpackData::Slice(Some(pixels)),
            );
        }
    }
}

/// Captures the rendered video rectangle from the active OpenGL framebuffer and writes a
/// valid compressed RGB PNG to `path` (works seamlessly with zero-copy DMA-BUF + HDR tone-mapping).
pub fn capture_viewport_png(
    gl: &glow::Context,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    path: &std::path::Path,
) -> Result<(), String> {
    if w <= 0 || h <= 0 {
        return Err("empty capture viewport".into());
    }
    let uw = w as usize;
    let uh = h as usize;
    let mut rgba = vec![0u8; uw * uh * 4];
    unsafe {
        gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
        gl.read_pixels(
            x,
            y,
            w,
            h,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelPackData::Slice(Some(&mut rgba)),
        );
    }
    let png = encode_rgb_png_flipped(&rgba, w as u32, h as u32);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, png).map_err(|e| format!("write screenshot: {e}"))
}

fn encode_rgb_png_flipped(rgba_bottom_up: &[u8], w: u32, h: u32) -> Vec<u8> {
    let uw = w as usize;
    let uh = h as usize;
    let mut raw = Vec::with_capacity((uw * 3 + 1) * uh);
    for row in (0..uh).rev() {
        raw.push(0); // PNG filter type 0 (None)
        let base = row * uw * 4;
        for col in 0..uw {
            let p = base + col * 4;
            raw.push(rgba_bottom_up[p]);
            raw.push(rgba_bottom_up[p + 1]);
            raw.push(rgba_bottom_up[p + 2]);
        }
    }
    let idat = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);

    let mut out = Vec::with_capacity(idat.len() + 64);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IDAT", &idat);
    write_png_chunk(&mut out, *b"IEND", &[]);
    out
}

fn write_png_chunk(dst: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
    dst.extend_from_slice(&tag);
    dst.extend_from_slice(data);
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    dst.extend_from_slice(&(!crc).to_be_bytes());
}
