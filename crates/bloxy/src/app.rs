use crate::camera::Camera;
use renderer::Renderer;
use sgpu::SgpuInititizationInfo;
use simple_window::{KeyCode, Window};

pub struct Application {
    camera: Camera,
    renderer: Renderer,
}

impl simple_window::Application for Application {
    fn new(window: &Window) -> Self {
        sgpu::sgpu_init(&SgpuInititizationInfo::default_from_window(window));

        let size = window.inner_size();
        let camera = Camera::new(glam::vec3(0.0, 40.0, 0.0), size.width as f32 / size.height as f32, -std::f64::consts::FRAC_PI_2, -0.3);
        let renderer = Renderer::new();

        Application {
            camera,
            renderer,
        }
    }

    fn update(&mut self, update_info: &simple_window::UpdateInfo) {
        self.camera.process_input(update_info.input_manager, update_info.dt);
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.camera.resize(width, height);
        self.renderer.resize(width, height);
    }
}
