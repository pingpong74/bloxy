use crate::camera::Camera;
use crate::model_scene::{self, ModelScene, VoxelFormat};
use renderer::{CameraData, Renderer};
use simple_window::{UpdateInfo, Window};

pub struct Application {
    camera: Camera,
    renderer: Renderer,
    scene: ModelScene,

    width: u32,
    height: u32,
    time: f64,

    is_cursor_locked: bool,
}

impl simple_window::Application for Application {
    fn new(window: &Window) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let camera = Camera::new(glam::vec3(-3.0, 7.0, 22.0), width as f32 / height as f32, -std::f64::consts::FRAC_PI_2, -0.19);
        let mut renderer = Renderer::new(window, width, height, &model_scene::materials());
        let scene = ModelScene::new(&mut renderer, VoxelFormat::SixtyFourTree);

        Application {
            camera,
            renderer,
            scene,
            width,
            height,
            time: 0.0,

            is_cursor_locked: true,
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

        self.scene.update(self.time as f32, &mut self.renderer);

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
