pub mod font;
pub mod features;
pub mod matcher;
pub mod generator;
pub mod color;
pub mod preset;
pub mod shaping;
pub mod engine;
pub mod animation;
pub mod decode;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
