use simple_window::WindowInfo;

mod app;
mod camera;
mod generation;
mod scene;

fn main() {
    simple_window::run::<app::Application>(0.2, WindowInfo::default().with_cursor_captured(true));
}
