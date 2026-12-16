use crate::{FrameData, Resources};
use sgpu::{ComputePipeline, ShaderModule};
use sgpu_taskgraph::{PassBufferId, PassImageId, PassTlasId, TaskGraph};

const SHADER_MODULE: &'static [u8] = &[];

mod primary;

pub(crate) fn build_task_graph(taskgraph: &mut TaskGraph<'static, Resources, FrameData>, pipelines: Pipelines) {
    taskgraph.add_node::<primary::PrimaryPass>(pipelines.primary);
}

pub(crate) struct Pipelines {
    pub(crate) primary: ComputePipeline,
}

impl Pipelines {
    fn new() -> Self {
        Self {
            primary: sgpu::create_compute_pipeline(&ShaderModule {
                spirv: SHADER_MODULE,
                entry: "primary::primary_main",
                ..Default::default()
            }),
        }
    }
}
