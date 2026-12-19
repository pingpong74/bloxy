use sgpu::{QueueType, TlasBuild};
use sgpu_taskgraph::{Node, PassBuffer, PassTlas, access};

use crate::acceleration_structure::AccelerationStructureBuildMode;

use super::{FrameData, Resources};

pub(super) struct UploadPass {
    voxel_volume_buffer: PassBuffer<access::TransferWrite>,
    voxel_volume_instance_buffer: PassBuffer<access::TransferWrite>,
    voxel_volume_meta_buffer: PassBuffer<access::TransferWrite>,
    staging_buffer: PassBuffer<access::TransferRead>,
}

impl Node<Resources, FrameData> for UploadPass {
    type Config = ();
    const QUEUE: QueueType = QueueType::Transfer;

    fn declare(resources: &Resources, _: &Self::Config, write: &mut sgpu_taskgraph::NodeWriter) -> Self {
        UploadPass {
            voxel_volume_buffer: write.buffer(resources.voxel_volume_buffer),
            voxel_volume_instance_buffer: write.buffer(resources.voxel_volume_instance_buffer),
            voxel_volume_meta_buffer: write.buffer(resources.voxel_volume_meta_buffer),
            staging_buffer: write.buffer(resources.staging_buffer),
        }
    }

    fn execute(&self, data: &FrameData, context: &mut sgpu_taskgraph::ExecutionContext<'_>) {
        let staging_buffer = context.buffer(self.staging_buffer);
        let voxel_volume_buffer = context.buffer(self.voxel_volume_buffer);
        let voxel_volume_instance_buffer = context.buffer(self.voxel_volume_instance_buffer);
        let voxel_volume_meta_buffer = context.buffer(self.voxel_volume_meta_buffer);

        if let Some(uploads) = data.pending_uploads.get(&voxel_volume_buffer) {
            context.cmd().copy_buffer(staging_buffer, voxel_volume_buffer, &uploads);
        }

        if let Some(uploads) = data.pending_uploads.get(&voxel_volume_instance_buffer) {
            context.cmd().copy_buffer(staging_buffer, voxel_volume_instance_buffer, &uploads);
        }

        if let Some(uploads) = data.pending_uploads.get(&voxel_volume_meta_buffer) {
            context.cmd().copy_buffer(staging_buffer, voxel_volume_meta_buffer, &uploads);
        }
    }
}

pub(super) struct TlasUpdate {
    tlas: PassTlas<access::AccelerationStructureBuildWrite>,
    instance_buffer: PassBuffer<access::AccelerationStructureBuildInputRead>,
    scratch_buffer: PassBuffer<access::AccelerationStructureBuildReadWrite>,
}

impl Node<Resources, FrameData> for TlasUpdate {
    type Config = ();
    const QUEUE: QueueType = QueueType::Compute;

    fn declare(resources: &Resources, _: &Self::Config, write: &mut sgpu_taskgraph::NodeWriter) -> Self {
        Self {
            tlas: write.tlas(resources.tlas),
            instance_buffer: write.buffer(resources.voxel_volume_instance_buffer),
            scratch_buffer: write.buffer(resources.tlas_scratch),
        }
    }

    fn execute(&self, data: &FrameData, context: &mut sgpu_taskgraph::ExecutionContext<'_>) {
        let tlas = context.tlas(self.tlas);
        let instances = context.buffer(self.instance_buffer);
        let scratch = context.buffer(self.scratch_buffer);

        let build_mode = match data.tlas_build_mode {
            AccelerationStructureBuildMode::Build => TlasBuild::Build(tlas),
            AccelerationStructureBuildMode::Update => TlasBuild::Update {
                src: tlas,
                dst: tlas,
            },
            AccelerationStructureBuildMode::None => return,
        };

        context.cmd().build_tlas(build_mode, instances, data.num_instances, scratch);
    }
}
