//! The capabilities a renderer wants beyond the GL 3.3 / ES 3.0 floor, each
//! with the ways to get it: core in desktop GL or GL ES from a version, or
//! an extension.

use std::fmt;

use super::GlVersion;

/// One way to get a capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Route {
    /// Core from this version (desktop or ES, as the version says).
    Core(GlVersion),
    /// The extension of this name, as `GL_EXTENSIONS` lists it.
    Extension(&'static str),
}

impl fmt::Display for Route {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(version) => write!(f, "core in {version}"),
            Self::Extension(name) => f.write_str(name),
        }
    }
}

/// A limit a capability needs beyond its route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Needs {
    Nothing,
    /// `GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS` above zero (ES 3.1 allows none).
    VertexStorageBlocks,
}

macro_rules! capabilities {
    ($( $(#[$doc:meta])* $cap:ident: $needs:ident [$($route:expr),* $(,)?] ),* $(,)?) => {
        /// What a renderer can ask a GL context for.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Capability {
            $( $(#[$doc])* $cap, )*
        }

        impl Capability {
            /// Every capability, in declaration order.
            pub const ALL: &'static [Capability] = &[$(Capability::$cap),*];

            /// The ways to get it, best first.
            #[must_use]
            pub const fn routes(self) -> &'static [Route] {
                match self {
                    $( Capability::$cap => {
                        const ROUTES: &[Route] = &[$($route),*];
                        ROUTES
                    } )*
                }
            }

            /// The limit it needs beyond its route.
            #[must_use]
            pub const fn needs(self) -> Needs {
                match self {
                    $( Capability::$cap => Needs::$needs, )*
                }
            }

            /// Its name as written here.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $( Capability::$cap => stringify!($cap), )*
                }
            }
        }
    };
}

const fn gl(major: u8, minor: u8) -> Route {
    Route::Core(GlVersion::gl(major, minor))
}

const fn es(major: u8, minor: u8) -> Route {
    Route::Core(GlVersion::es(major, minor))
}

const fn ext(name: &'static str) -> Route {
    Route::Extension(name)
}

capabilities! {
    /// `glFenceSync`, frames in flight.
    Sync: Nothing [gl(3, 2), es(3, 0), ext("GL_ARB_sync")],
    /// Buffer textures (`samplerBuffer`), vertex pulling below SSBOs.
    TextureBuffer: Nothing [gl(3, 1), es(3, 2), ext("GL_EXT_texture_buffer"), ext("GL_OES_texture_buffer")],
    /// `glDrawElementsBaseVertex`.
    BaseVertex: Nothing [gl(3, 2), es(3, 2), ext("GL_OES_draw_elements_base_vertex"), ext("GL_EXT_draw_elements_base_vertex")],
    /// A first instance other than zero in draws.
    BaseInstance: Nothing [gl(4, 2), ext("GL_ARB_base_instance"), ext("GL_EXT_base_instance")],
    /// `glDrawElementsIndirect`.
    DrawIndirect: Nothing [gl(4, 0), es(3, 1), ext("GL_ARB_draw_indirect")],
    /// `glMultiDrawElementsIndirect`.
    MultiDrawIndirect: Nothing [gl(4, 3), ext("GL_ARB_multi_draw_indirect"), ext("GL_EXT_multi_draw_indirect")],
    /// `glMultiDrawElementsIndirectCount`.
    IndirectCount: Nothing [gl(4, 6), ext("GL_ARB_indirect_parameters")],
    /// `gl_BaseInstance` and `gl_DrawID` in shaders.
    ShaderDrawParameters: Nothing [gl(4, 6), ext("GL_ARB_shader_draw_parameters")],
    /// Compute shaders.
    ComputeShader: Nothing [gl(4, 3), es(3, 1), ext("GL_ARB_compute_shader")],
    /// Shader storage buffers.
    StorageBuffer: Nothing [gl(4, 3), es(3, 1), ext("GL_ARB_shader_storage_buffer_object")],
    /// Shader storage buffers read by vertex shaders.
    StorageInVertex: VertexStorageBlocks [gl(4, 3), es(3, 1), ext("GL_ARB_shader_storage_buffer_object")],
    /// Image load and store, `glMemoryBarrier`.
    ImageLoadStore: Nothing [gl(4, 2), es(3, 1), ext("GL_ARB_shader_image_load_store")],
    /// `layout(binding = n)` in shaders.
    LayoutBinding: Nothing [gl(4, 2), es(3, 1), ext("GL_ARB_shading_language_420pack")],
    /// `layout(location = n)` on varyings, separate programs.
    SeparateShaderObjects: Nothing [gl(4, 1), es(3, 1), ext("GL_ARB_separate_shader_objects"), ext("GL_EXT_separate_shader_objects")],
    /// `unpackUnorm4x8` and friends in shaders.
    ShadingLanguagePacking: Nothing [gl(4, 2), es(3, 1), ext("GL_ARB_shading_language_packing")],
    /// Immutable buffers, persistent and coherent mapping.
    BufferStorage: Nothing [gl(4, 4), ext("GL_ARB_buffer_storage"), ext("GL_EXT_buffer_storage")],
    /// Immutable textures (`glTexStorage2D`).
    TextureStorage: Nothing [gl(4, 2), es(3, 0), ext("GL_ARB_texture_storage")],
    /// Direct state access (`glCreateBuffers`, `glNamedBufferStorage`).
    DirectStateAccess: Nothing [gl(4, 5), ext("GL_ARB_direct_state_access")],
    /// `glClipControl`: zero-to-one depth, upper-left origin.
    ClipControl: Nothing [gl(4, 5), ext("GL_ARB_clip_control"), ext("GL_EXT_clip_control")],
    /// Debug output, object labels, debug groups.
    Debug: Nothing [gl(4, 3), es(3, 2), ext("GL_KHR_debug")],
    /// Program binaries to cache linked programs.
    ProgramBinary: Nothing [gl(4, 1), es(3, 0), ext("GL_ARB_get_program_binary"), ext("GL_OES_get_program_binary")],
    /// `GL_TIMESTAMP` and time-elapsed queries.
    TimerQuery: Nothing [gl(3, 3), ext("GL_ARB_timer_query"), ext("GL_EXT_disjoint_timer_query")],
    /// Vertex, primitive and fragment counters.
    PipelineStatistics: Nothing [gl(4, 6), ext("GL_ARB_pipeline_statistics_query")],
    /// Anisotropic filtering.
    Anisotropy: Nothing [gl(4, 6), ext("GL_ARB_texture_filter_anisotropic"), ext("GL_EXT_texture_filter_anisotropic")],
    /// `glInvalidateFramebuffer`: attachments not stored.
    InvalidateFramebuffer: Nothing [gl(4, 3), es(3, 0), ext("GL_ARB_invalidate_subdata")],
    /// Blend state per colour attachment (`glBlendFunci`).
    IndexedBlend: Nothing [gl(4, 0), es(3, 2), ext("GL_ARB_draw_buffers_blend"), ext("GL_OES_draw_buffers_indexed"), ext("GL_EXT_draw_buffers_indexed")],
    /// Rendering to 16- and 32-bit float colour attachments.
    ColorBufferFloat: Nothing [gl(3, 0), es(3, 2), ext("GL_EXT_color_buffer_float")],
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_capability_has_a_route() {
        for &cap in Capability::ALL {
            assert!(!cap.routes().is_empty(), "{cap}");
            for route in cap.routes() {
                if let Route::Extension(name) = route {
                    assert!(name.starts_with("GL_"), "{cap}: {name}");
                }
            }
        }
        assert_eq!(
            Capability::StorageInVertex.needs(),
            Needs::VertexStorageBlocks
        );
        assert_eq!(
            Route::Core(GlVersion::es(3, 1)).to_string(),
            "core in OpenGL ES 3.1"
        );
    }
}
