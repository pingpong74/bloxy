use sgpu::{ComputePipeline, QueueType};
use sgpu_taskgraph::{Node, PassBuffer, PassImageView, PassTlas, access};
use shaders::primary::PushConstants;

use super::{FrameData, Resources};

pub(super) struct PrimaryPass {
    tlas: PassTlas<access::ComputeShaderAccelerationStructureRead>,

    // in voxel volume
    voxel_volume_meta_buffer: PassBuffer<access::ComputeRead>,
    voxel_volume_instance_buffer: PassBuffer<access::ComputeRead>,
    voxel_volume_buffer: PassBuffer<access::ComputeRead>,

    // materials
    materials_buffer: PassBuffer<access::ComputeRead>,

    // out
    output_img: PassImageView<access::ComputeWrite>,

    primary_pipeline: ComputePipeline,
}

impl Node<Resources, FrameData> for PrimaryPass {
    type Config = ComputePipeline;
    const QUEUE: QueueType = QueueType::Graphics;

    fn declare(resources: &Resources, primary_pipeline: &Self::Config, write: &mut sgpu_taskgraph::NodeWriter) -> Self {
        Self {
            tlas: write.tlas(resources.tlas),

            voxel_volume_buffer: write.buffer(resources.voxel_volume_buffer),
            voxel_volume_instance_buffer: write.buffer(resources.voxel_volume_instance_buffer),
            voxel_volume_meta_buffer: write.buffer(resources.voxel_volume_meta_buffer),

            materials_buffer: write.buffer(resources.materials_buffer),

            output_img: write.default_view(resources.output_img),

            primary_pipeline: *primary_pipeline,
        }
    }

    fn execute(&self, data: &FrameData, context: &mut sgpu_taskgraph::ExecutionContext<'_>) {
        let tlas = context.tlas(self.tlas).descriptor_index();
        let voxel_volume_buffer = context.buffer(self.voxel_volume_buffer).descriptor_index();
        let voxel_volume_instance_buffer = context.buffer(self.voxel_volume_instance_buffer).descriptor_index();
        let voxel_volume_meta_data_buffer = context.buffer(self.voxel_volume_meta_buffer).descriptor_index();
        let material_buffer = context.buffer(self.materials_buffer).descriptor_index();
        let output = context.storage_id(self.output_img);

        context.cmd().bind_compute_pipeline(&self.primary_pipeline);

        context.cmd().push_constants(&PushConstants {
            tlas,
            voxel_volume_buffer,
            voxel_volume_instance_buffer,
            voxel_volume_meta_data_buffer,
            material_buffer,
            output,
            camera_pos: data.camera.position.to_array(),
            forward: data.camera.forward.to_array(),
            right: data.camera.right.to_array(),
            up: data.camera.up.to_array(),
            fov_scale: data.camera.fov_scale,
            aspect: data.camera.aspect,
            resolution: [
                data.width,
                data.height,
            ],
            num_materials: data.num_materials,
            _pad: 0,
        });

        context.cmd().dispatch(data.width.div_ceil(8), data.height.div_ceil(8), 1);
    }
}
