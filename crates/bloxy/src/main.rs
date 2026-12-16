use simple_window::WindowInfo;

mod app;
mod camera;

fn main() {
    simple_window::run::<app::Application>(0.2, WindowInfo::default().with_cursor_captured(true));
}
