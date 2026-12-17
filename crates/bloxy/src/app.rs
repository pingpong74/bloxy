use crate::camera::Camera;
use common_types::{VOXEL_WIDTH, voxel_volume::test_volume};
use glam::{Quat, UVec3, Vec3};
use renderer::{CameraData, Renderer, VoxelVolumeInstanceId};
use simple_window::{UpdateInfo, Window};

pub struct Application {
    camera: Camera,
    renderer: Renderer,

    width: u32,
    height: u32,
    time: f64,

    is_cursor_locked: bool,

    volumes: [VoxelVolumeInstanceId; 2],
}

impl simple_window::Application for Application {
    fn new(window: &Window) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let camera = Camera::new(glam::vec3(0.0, 1.6, 3.2), width as f32 / height as f32, -std::f64::consts::FRAC_PI_2, -0.18);
        let mut renderer = Renderer::new(window, width, height);

        let dimensions = UVec3::new(20, 20, 10);
        let voxel_volume_id = renderer.new_voxel_volume(test_volume(dimensions)).expect("staging buffer is large enough for the test volume");
        let volume_1 = renderer.new_voxel_volume_instance(voxel_volume_id, Vec3::ZERO, Quat::IDENTITY, Vec3::ONE).expect("Should work");
        let volume_2 = renderer.new_voxel_volume_instance(voxel_volume_id, Vec3::new(5.0, 2.0, 0.0), Quat::from_euler(glam::EulerRot::XYX, 0.2, 0.1, 0.45), Vec3::ONE).expect("Should work");
        renderer.upload_and_build();

        Application {
            camera,
            renderer,
            width,
            height,
            time: 0.0,

            is_cursor_locked: true,

            volumes: [volume_1, volume_2],
        }
    }

    fn update(&mut self, update_info: &UpdateInfo) {
        if self.is_cursor_locked {
            self.camera.process_input(update_info.input_manager, update_info.dt);
        }

        if update_info.input_manager.just_pressed(simple_window::KeyCode::Escape) {
            if self.is_cursor_locked {
                update_info.window.set_cursor_grab(simple_window::CursorGrabMode::None).unwrap();
                update_info.window.set_cursor_visible(true);

                self.is_cursor_locked = false;
            } else {
                update_info.window.set_cursor_grab(simple_window::CursorGrabMode::Locked).unwrap();
                update_info.window.set_cursor_visible(false);

                self.is_cursor_locked = true;
            }
        }

        if update_info.width == 0 || update_info.height == 0 {
            return;
        }

        // As it would turn out, windows can somehow be resized before we get the resize event
        // probably related to sgpu not returning VK_OUT_OF_DATE or smt in `Swapchain::present`.
        if update_info.width != self.width || update_info.height != self.height {
            self.resize(update_info.width, update_info.height);
        }

        {
            let t = self.time as f32;

            let pos_1 = Vec3::new(-18.0, (t * 1.5).sin() * 0.5, 0.0) * 0.25;
            let rot_1 = Quat::from_rotation_y(t * 0.7);
            let scale_1 = Vec3::ONE;

            let pos_2 = Vec3::new(18.0 + t.cos() * 1.5, 2.0 + (t * 2.0).sin() * 0.75, t.sin() * 1.5) * 0.25;
            let rot_2 = Quat::from_euler(glam::EulerRot::YXZ, t * 0.8, t * 0.5, 0.45);
            let scale_2 = Vec3::splat(1.0 + (t * 1.2).sin() * 0.15);

            self.renderer.update_voxel_volume_instance(self.volumes[0], pos_1, rot_1, scale_1);
            self.renderer.update_voxel_volume_instance(self.volumes[1], pos_2, rot_2, scale_2);
        }

        self.renderer.render(&CameraData {
            position: self.camera.position(),
            forward: self.camera.forward(),
            right: self.camera.right(),
            up: self.camera.up(),
            fov_scale: self.camera.fov_scale(),
            aspect: self.camera.aspect,
        });

        self.time += update_info.dt;
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.width = width;
        self.height = height;

        self.camera.resize(width, height);
        self.renderer.resize(width, height);
    }
}
