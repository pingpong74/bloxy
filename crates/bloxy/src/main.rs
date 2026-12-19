use simple_window::WindowInfo;

mod app;
mod camera;
mod model_scene;
mod vox_models;

fn main() {
    simple_window::run::<app::Application>(0.2, WindowInfo::default().with_cursor_captured(true));
}
