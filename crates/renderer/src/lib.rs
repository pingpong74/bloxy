use std::collections::HashMap;

use common_types::{MaterialMetaData, voxel_volume::VoxelVolume};
use glam::{Quat, Vec3};
use sgpu::{Image, ImageDescription, ImageUsage, MemoryType, PipelineStage, SgpuInititizationInfo, Swapchain, SwapchainDescription, SwapchainError};
use sgpu_taskgraph::{ExternalWait, PassBufferId, PassImageId, PassTlasId, TaskGraph};
use slotmap::DefaultKey;

use crate::acceleration_structure::{AccelerationStructure, AccelerationStructureBuildMode};
use crate::materials::Materials;
use crate::passes::{Pipelines, build_task_graph};

pub use shaders::VOXEL_WIDTH;

mod acceleration_structure;
mod materials;
mod passes;
mod storage;

#[derive(Clone, Copy)]
pub struct VoxelVolumeId {
    pub(crate) id: DefaultKey,
}

#[derive(Clone, Copy)]
pub struct VoxelVolumeInstanceId {
    pub(crate) id: DefaultKey,
}

#[derive(Clone, Copy)]
pub struct CameraData {
    pub position: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub fov_scale: f32,
    pub aspect: f32,
}

// Currently, acceleration structure is build using the temporay .upload function
// This will change in future

pub struct Renderer {
    swapchain: Swapchain,
    graph: TaskGraph<'static, Resources, FrameData>,
    res: Resources,
    width: u32,
    height: u32,

    acceleration_structure: AccelerationStructure,
    materials: Materials,
    pipelines: Pipelines,
}

impl Renderer {
    pub fn new(window: &simple_window::Window, width: u32, height: u32, material_data: &[MaterialMetaData]) -> Self {
        sgpu::sgpu_init(&SgpuInititizationInfo {
            ray_tracing: true,
            enable_sync_validation: false,
            enable_validation_layers: false,
            ..SgpuInititizationInfo::default_from_window(window)
        })
        .expect("failed to initialize sgpu");

        let materials = Materials::new(material_data);

        let width = width.max(1);
        let height = height.max(1);

        let swapchain = sgpu::create_swapchain(
            window,
            &SwapchainDescription {
                format: sgpu::Format::Bgra8Unorm,
                frames_in_flight: 2,
                width,
                height,
                ..Default::default()
            },
        );
        let acceleration_structure = AccelerationStructure::new(swapchain.frame_count());

        let pipelines = Pipelines::new(swapchain.format());

        let mut graph = TaskGraph::new(swapchain.frame_count());
        let res = Resources {
            swapchain: graph.add_image(Image::default()),
            output_img: graph.create_persistent_image(
                &ImageDescription {
                    usage: ImageUsage::STORAGE | ImageUsage::SAMPLED,
                    format: sgpu::Format::Rgba16Float,
                    extent: sgpu::Extent3D {
                        width,
                        height,
                        depth: 1,
                    },
                    memory_type: MemoryType::DeviceLocal,
                    ..Default::default()
                },
                true,
            ),

            tlas: graph.add_tlas(acceleration_structure.tlas()),
            tlas_scratch: graph.add_buffer(acceleration_structure.tlas_scratch_buffer()),

            voxel_volume_meta_buffer: graph.add_buffer(acceleration_structure.voxel_volume_meta_buffer()),
            voxel_volume_instance_buffer: graph.add_buffer(acceleration_structure.voxel_volume_instance_buffer()),
            voxel_volume_buffer: graph.add_buffer(acceleration_structure.voxel_volume_buffer()),
            staging_buffer: graph.add_buffer(acceleration_structure.staging_buffer()),
            materials_buffer: graph.add_buffer(materials.buffer()),
        };

        build_task_graph(&mut graph, &pipelines);
        graph.present_target(res.swapchain);
        graph.compile(&res).expect("failed to compile the task graph");

        //graph.set_node_timing(true);

        Self {
            swapchain,
            graph,
            res,
            width,
            height,
            acceleration_structure,
            materials,
            pipelines,
        }
    }

    pub fn render(&mut self, camera: &CameraData) {
        let (width, height) = self.swapchain.extent();
        if width == 0 || height == 0 {
            return;
        }

        let acquired = match self.swapchain.acquire_image() {
            Ok(image) => image,
            Err(SwapchainError::OutOfDate | SwapchainError::Suboptimal) => {
                self.resize(self.width, self.height);
                return;
            }
            Err(error) => panic!("Failed to acquire swapchain image: {error}"),
        };

        self.graph.set_image(self.res.swapchain, acquired.image());

        self.graph.set_buffer(self.res.voxel_volume_buffer, self.acceleration_structure.voxel_volume_buffer());
        self.graph.set_buffer(self.res.voxel_volume_meta_buffer, self.acceleration_structure.voxel_volume_meta_buffer());
        self.graph.set_buffer(self.res.voxel_volume_instance_buffer, self.acceleration_structure.voxel_volume_instance_buffer());
        self.graph.set_buffer(self.res.staging_buffer, self.acceleration_structure.staging_buffer());

        let counters = self.graph.execute(
            &FrameData {
                camera: *camera,
                tlas_build_mode: self.acceleration_structure.build_mode(),
                num_instances: self.acceleration_structure.instance_count(),
                pending_uploads: self.acceleration_structure.get_uploads(),
                num_materials: self.materials.len(),
                width,
                height,
            },
            Some(&acquired),
            &self
                .acceleration_structure
                .take_external_waits()
                .into_iter()
                .map(|counter| ExternalWait {
                    counter,
                    stage: PipelineStage::ALL_COMMANDS,
                })
                .collect::<Vec<_>>(),
        );
        // Counters are returned in Graphics, Compute, Transfer order. Graphics is
        // always present and its last submit transitively waits on the other queues.
        let counter = counters[0];

        self.acceleration_structure.set_last_submitted(counter);
        self.acceleration_structure.complete_staging_batch(counter);
        match self.swapchain.present(&acquired) {
            Ok(()) if !acquired.is_suboptimal() => {}
            Ok(()) | Err(SwapchainError::OutOfDate | SwapchainError::Suboptimal) => {
                self.resize(self.width, self.height);
            }
            Err(error) => panic!("Failed to present swapchain image: {error}"),
        }

        if let Some(node_timings) = self.graph.node_timings() {
            println!("{:#?}", node_timings.nodes);
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.width = width;
        self.height = height;
        self.graph.resize(width, height);
        self.swapchain.resize(width, height);
    }

    /// This creates a new voxel volume on the GPU. However, it has not yet been instantiated (uploads at the start of next frame)
    pub fn new_voxel_volume(&mut self, voxel_volume: VoxelVolume) -> Option<VoxelVolumeId> {
        self.acceleration_structure.new_voxel_volume(voxel_volume)
    }

    pub fn remove_voxel_volume(&mut self, voxel_volume_id: VoxelVolumeId) {
        self.acceleration_structure.remove_voxel_volume(voxel_volume_id);
    }

    /// This creates an instance of a given voxel volume at the fixed voxel scale = VOXEL_WIDTH.
    pub fn new_voxel_volume_instance(&mut self, volume_id: VoxelVolumeId, position: Vec3, rotation: Quat) -> Option<VoxelVolumeInstanceId> {
        self.acceleration_structure.new_voxel_volume_instance(volume_id, position, rotation)
    }

    /// Updates the transform (position and rotation) of the given voxel volume instance.
    pub fn update_voxel_volume_instance(&mut self, instance_id: VoxelVolumeInstanceId, position: Vec3, rotation: Quat) {
        self.acceleration_structure.update_voxel_volume_instance(instance_id, position, rotation);
    }

    pub fn remove_voxel_volume_instance(&mut self, instance_id: VoxelVolumeInstanceId) {
        self.acceleration_structure.remove_voxel_volume_instance(instance_id);
    }

    pub fn upload_and_build(&mut self) {
        self.acceleration_structure.upload_and_build();
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        sgpu::wait_idle();

        self.pipelines.destroy();
        self.acceleration_structure.destroy();
        self.materials.destroy();
    }
}

#[derive(Clone)]
pub(crate) struct FrameData {
    pub(crate) camera: CameraData,
    pub(crate) pending_uploads: HashMap<sgpu::Buffer, Vec<sgpu::BufferCopyRegion>>,
    pub(crate) num_materials: u32,
    pub(crate) tlas_build_mode: AccelerationStructureBuildMode,
    pub(crate) num_instances: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

pub(crate) struct Resources {
    pub(crate) tlas: PassTlasId,
    pub(crate) tlas_scratch: PassBufferId,

    pub(crate) voxel_volume_meta_buffer: PassBufferId,
    pub(crate) voxel_volume_instance_buffer: PassBufferId,
    pub(crate) voxel_volume_buffer: PassBufferId,

    pub(crate) staging_buffer: PassBufferId,
    pub(crate) materials_buffer: PassBufferId,

    pub(crate) output_img: PassImageId,
    pub(crate) swapchain: PassImageId,
}
