use glam::{Mat4, UVec2};
use sgpu::{ComputePipeline, ImageAspect, ImageSubresources, ImageViewDescription, QueueType};
use sgpu_taskgraph::{Node, PassBuffer, PassImageView, PassTlas, access};
use shaders::primary::PushConstants;

use super::{FrameData, Resources};

pub(super) struct PrimaryPass {
    tlas: PassTlas<access::ComputeShaderAccelerationStructureRead>,

    // in voxel volume
    voxel_volume_meta_buffer: PassBuffer<access::ComputeRead>,
    voxel_volume_instance_buffer: PassBuffer<access::ComputeRead>,
    voxel_volume_buffer: PassBuffer<access::ComputeRead>,

    // out
    output_img: PassImageView<access::ComputeWrite>,

    primary_pipeline: ComputePipeline,
}

impl Node<Resources, FrameData> for PrimaryPass {
    type Config = ComputePipeline;
    const QUEUE: sgpu::QueueType = QueueType::Graphics;

    fn declare(resources: &Resources, primary_pipeline: &Self::Config, write: &mut sgpu_taskgraph::NodeWriter) -> Self {
        Self {
            tlas: write.tlas(resources.tlas),

            voxel_volume_buffer: write.buffer(resources.voxel_volume_buffer),
            voxel_volume_instance_buffer: write.buffer(resources.voxel_volume_instance_buffer),
            voxel_volume_meta_buffer: write.buffer(resources.voxel_volume_meta_buffer),

            output_img: write.view(
                resources.output_img,
                &ImageViewDescription {
                    view_type: sgpu::ImageViewType::Type2D,
                    subresources: ImageSubresources {
                        aspect: ImageAspect::COLOR,
                        mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                },
            ),

            primary_pipeline: *primary_pipeline,
        }
    }

    fn execute(&self, data: &FrameData, context: &mut sgpu_taskgraph::ExecutionContext<'_>) {
        let tlas = context.tlas(self.tlas).descriptor_index();
        let voxel_volume_buffer = context.buffer(self.voxel_volume_buffer).descriptor_index();
        let voxel_volume_instance_buffer = context.buffer(self.voxel_volume_instance_buffer).descriptor_index();
        let voxel_volume_meta_data_buffer = context.buffer(self.voxel_volume_meta_buffer).descriptor_index();
        let output = context.storage_id(self.output_img);

        context.cmd().push_constants(&PushConstants {
            tlas,
            voxel_volume_buffer,
            voxel_volume_instance_buffer,
            voxel_volume_meta_data_buffer,
            output,
            resolution: [
                data.width,
                data.height,
            ],
            inv_view_proj: data.inv_view_proj.to_cols_array(),
            _pad: [0; 2],
        });

        context.cmd().dispatch((data.width + 7) / 8, (data.height + 7) / 8, 1);
    }
}
