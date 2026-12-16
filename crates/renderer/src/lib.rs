use common_types::voxel_volume::{VoxelVolume, test_volume};
use glam::{Quat, UVec3, Vec3};
use sgpu::{Image, ImageDescription, ImageUsage, MemoryType, SgpuInititizationInfo, Swapchain, SwapchainDescription};
use sgpu_taskgraph::{PassBufferId, PassImageId, PassTlasId, TaskGraph};
use slotmap::DefaultKey;

use crate::acceleration_structure::AccelerationStructure;
use crate::passes::{Pipelines, build_task_graph};

mod acceleration_structure;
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

#[derive(Clone, Copy)]
pub(crate) struct FrameData {
    pub(crate) camera: CameraData,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

// Currently, acceleration structure is build using the temporay .upload function
// This will change in future

pub struct Renderer {
    swapchain: Swapchain,
    graph: TaskGraph<'static, Resources, FrameData>,
    res: Resources,

    acceleration_structure: AccelerationStructure,
    pipelines: Pipelines,
}

impl Renderer {
    pub fn new(window: &simple_window::Window, width: u32, height: u32) -> Self {
        sgpu::sgpu_init(&SgpuInititizationInfo {
            ray_tracing: true,
            ..SgpuInititizationInfo::default_from_window(window)
        });

        let mut acceleration_structure = AccelerationStructure::new();

        let dimensions = UVec3::new(20, 20, 10);
        let voxel_volume_id = acceleration_structure.new_voxel_volume(test_volume(dimensions)).expect("staging buffer is large enough for the test volume");
        acceleration_structure.new_voxel_volume_instance(voxel_volume_id, Vec3::ZERO, Quat::IDENTITY, Vec3::ONE).expect("Should work");
        acceleration_structure.new_voxel_volume_instance(voxel_volume_id, Vec3::new(5.0, 2.0, 0.0), Quat::from_euler(glam::EulerRot::XYX, 0.2, 0.1, 0.45), Vec3::ONE).expect("Should work");
        acceleration_structure.upload();

        let width = width.max(1);
        let height = height.max(1);

        let swapchain = sgpu::create_swapchain(
            window,
            &SwapchainDescription {
                format: sgpu::Format::Bgra8Unorm,
                frames_in_flight: 2,
                width,
                height,
            },
        );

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

            voxel_volume_meta_buffer: graph.add_buffer(acceleration_structure.voxel_volume_meta_buffer()),
            voxel_volume_instance_buffer: graph.add_buffer(acceleration_structure.voxel_volume_instance_buffer()),
            voxel_volume_buffer: graph.add_buffer(acceleration_structure.voxel_volume_buffer()),
        };

        build_task_graph(&mut graph, &pipelines);
        graph.present_target(res.swapchain);
        graph.compile(&res).expect("failed to compile the task graph");

        Self {
            swapchain,
            graph,
            res,
            acceleration_structure,
            pipelines,
        }
    }

    pub fn render(&mut self, camera: &CameraData) {
        let (width, height) = self.swapchain.extent();
        if width == 0 || height == 0 {
            return;
        }

        let acquired = self.swapchain.acquire_image();

        self.graph.set_image(self.res.swapchain, acquired.image());

        let counter = self.graph.execute(
            &FrameData {
                camera: *camera,
                width,
                height,
            },
            Some(&acquired),
            &[],
        );

        self.swapchain.present(&acquired, counter);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.swapchain.resize(width, height);
        self.graph.resize(width, height);
    }

    /// This creates a new voxel volume on the GPU. However, it has not yet been instantiated (uploads at the start of next frame)
    pub fn new_volume(&mut self, voxel_volume: VoxelVolume) -> Option<VoxelVolumeId> {
        self.acceleration_structure.new_voxel_volume(voxel_volume)
    }

    /// This creates an instance of a goven voxel volume
    pub fn new_voxel_volume_instance(&mut self, volume_id: VoxelVolumeId, position: Vec3, rotation: Quat, scale: Vec3) -> Option<VoxelVolumeInstanceId> {
        self.acceleration_structure.new_voxel_volume_instance(volume_id, position, rotation, scale)
    }

    /// Updates the transform (position, rotation and scale) of the given voxel volume instance.
    pub fn update_voxel_volume_instance(&mut self, instance_id: VoxelVolumeInstanceId, position: Vec3, rotation: Quat, scale: Vec3) {
        unimplemented!()
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        sgpu::wait_idle();

        self.pipelines.destroy();
        self.acceleration_structure.destroy();
    }
}

pub(crate) struct Resources {
    pub(crate) tlas: PassTlasId,

    pub(crate) voxel_volume_meta_buffer: PassBufferId,
    pub(crate) voxel_volume_instance_buffer: PassBufferId,
    pub(crate) voxel_volume_buffer: PassBufferId,

    pub(crate) output_img: PassImageId,
    pub(crate) swapchain: PassImageId,
}
