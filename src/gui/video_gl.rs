//! OpenGL (`glow`) GPU-accelerated YUV -> RGB renderer for NV12, P010 (10-bit), and I420 frames.
//! Performs BT.709 color-space conversion directly in a fragment shader inside `egui::PaintCallback`.

use crate::video::{PixelFormat, VideoFrame};
use eframe::glow::{self, HasContext};

const VERT_SRC: &str = r#"#version 330 core
out vec2 v_uv;
void main() {
    // Fullscreen triangle covering clip space [-1, 1]
    vec2 pos = vec2(
        (gl_VertexID == 1) ? 3.0 : -1.0,
        (gl_VertexID == 2) ? 3.0 : -1.0
    );
    v_uv = vec2((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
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
// 0 = BT.601 (SD), 1 = BT.709 (HD+)
uniform int u_bt709;

void main() {
    float y_raw;
    float u_raw;
    float v_raw;

    if (u_format == 0 || u_format == 1) {
        y_raw = texture(u_tex_y, v_uv).r;
        vec2 uv = texture(u_tex_u, v_uv).rg;
        u_raw = uv.r;
        v_raw = uv.g;
    } else {
        y_raw = texture(u_tex_y, v_uv).r;
        u_raw = texture(u_tex_u, v_uv).r;
        v_raw = texture(u_tex_v, v_uv).r;
    }

    // Limited-range YCbCr -> RGB (BT.709 for HD+, BT.601 for SD)
    float y = (y_raw - 16.0 / 255.0) * (255.0 / 219.0);
    float u = (u_raw - 128.0 / 255.0) * (255.0 / 224.0);
    float v = (v_raw - 128.0 / 255.0) * (255.0 / 224.0);

    float r;
    float g;
    float b;
    if (u_bt709 == 1) {
        r = y + 1.5748 * v;
        g = y - 0.187324 * u - 0.468124 * v;
        b = y + 1.8556 * u;
    } else {
        r = y + 1.402 * v;
        g = y - 0.344136 * u - 0.714136 * v;
        b = y + 1.772 * u;
    }

    frag_color = vec4(clamp(vec3(r, g, b), 0.0, 1.0), 1.0);
}
"#;

pub struct VideoGlRenderer {
    program: glow::Program,
    vao: glow::VertexArray,
    tex_y: glow::Texture,
    tex_u: glow::Texture,
    tex_v: glow::Texture,
    u_tex_y: Option<glow::UniformLocation>,
    u_tex_u: Option<glow::UniformLocation>,
    u_tex_v: Option<glow::UniformLocation>,
    u_format: Option<glow::UniformLocation>,
    u_bt709: Option<glow::UniformLocation>,
    last_generation: u64,
    alloc_w: u32,
    alloc_h: u32,
    alloc_fmt: Option<PixelFormat>,
    has_frame: bool,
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
            let u_bt709 = gl.get_uniform_location(program, "u_bt709");

            Ok(Self {
                program,
                vao,
                tex_y,
                tex_u,
                tex_v,
                u_tex_y,
                u_tex_u,
                u_tex_v,
                u_format,
                u_bt709,
                last_generation: 0,
                alloc_w: 0,
                alloc_h: 0,
                alloc_fmt: None,
                has_frame: false,
            })
        }
    }

    pub fn upload_if_needed(&mut self, gl: &glow::Context, frame: &VideoFrame, generation: u64) {
        if self.has_frame && self.last_generation == generation {
            return;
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

        self.alloc_w = frame.width;
        self.alloc_h = frame.height;
        self.alloc_fmt = Some(frame.format);
        self.last_generation = generation;
        self.has_frame = true;
    }

    pub fn paint(&self, gl: &glow::Context) {
        if !self.has_frame {
            return;
        }
        let fmt_id = match self.alloc_fmt {
            Some(PixelFormat::Nv12) => 0,
            Some(PixelFormat::P010) => 1,
            Some(PixelFormat::I420) => 2,
            None => return,
        };

        unsafe {
            gl.use_program(Some(self.program));
            gl.uniform_1_i32(self.u_format.as_ref(), fmt_id);
            let bt709 = if self.alloc_h >= 720 { 1 } else { 0 };
            gl.uniform_1_i32(self.u_bt709.as_ref(), bt709);

            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex_y));
            gl.uniform_1_i32(self.u_tex_y.as_ref(), 0);

            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex_u));
            gl.uniform_1_i32(self.u_tex_u.as_ref(), 1);

            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex_v));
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

    pub fn destroy(&self, gl: &glow::Context) {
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
