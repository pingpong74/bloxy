use crate::{FrameData, Resources};
use sgpu::{BlendMode, ComputePipeline, CullMode, DepthStencilState, Format, FrontFace, PipelineOutputs, PolygonMode, PrimitiveTopology, RasterizationPipeline, RasterizationPipelineDescription, ShaderModule};
use sgpu_taskgraph::TaskGraph;

/// The single SPIR-V module the shader crate produced, at build time.
const SHADER_MODULE: &[u8] = include_bytes!(env!("SHADERS_SPV"));

mod post;
mod primary;
mod upload;

pub(crate) fn build_task_graph(taskgraph: &mut TaskGraph<'static, Resources, FrameData>, pipelines: &Pipelines) {
    taskgraph.add_node::<upload::TlasUpdate>(());
    taskgraph.add_node::<upload::UploadPass>(());
    taskgraph.add_node::<primary::PrimaryPass>(pipelines.primary);
    taskgraph.add_node::<post::PostPass>(post::PostConfig {
        pipeline: pipelines.post,
    });
}

#[derive(Clone, Copy)]
pub(crate) struct Pipelines {
    pub(crate) primary: ComputePipeline,
    pub(crate) post: RasterizationPipeline,
}

impl Pipelines {
    pub(crate) fn new(swapchain_format: Format) -> Self {
        let primary = sgpu::create_compute_pipeline(&ShaderModule {
            spirv: SHADER_MODULE,
            entry: "primary::primary_main",
            ..Default::default()
        });

        let post = sgpu::create_rasterization_pipeline(&RasterizationPipelineDescription {
            vertex: ShaderModule {
                spirv: SHADER_MODULE,
                entry: "post::fullscreen_vs",
                ..Default::default()
            },
            fragment: ShaderModule {
                spirv: SHADER_MODULE,
                entry: "post::present_fs",
                ..Default::default()
            },
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            polygon_mode: PolygonMode::Fill,
            depth_stencil: DepthStencilState::DISABLED,
            blend_mode: BlendMode::Opaque,
            outputs: PipelineOutputs {
                color: &[swapchain_format],
                depth: None,
                stencil: None,
            },
        });

        Self {
            primary,
            post,
        }
    }

    pub(crate) fn destroy(self) {
        sgpu::destroy_compute_pipeline(self.primary);
        sgpu::destroy_rasterization_pipeline(self.post);
    }
}
