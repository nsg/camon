mod ccl;
mod decoder;
pub mod detect_worker;
pub mod detector;
pub mod imgid;
mod mog2;
mod morph;
mod motion;
pub mod motion_settings;
pub mod ollama;
pub mod pipeline;
pub mod run_tracker;
pub mod tpue;
pub mod tuner;

// Consumed through the library crate root (examples/, integration tests);
// the binary crate reaches MotionDetector via the pipeline instead.
pub use detect_worker::{detect_queue, DetectQueueSender, DetectionWorker};
pub use detector::Detector;
pub use imgid::ImgidClient;
#[allow(unused_imports)]
pub use motion::{MotionBox, MotionDetector};
pub use motion_settings::{MotionSettingsStore, SettingsUpdate, TunerMode, UpdateError};
pub use ollama::OllamaClient;
pub use pipeline::{analyzer_body, spawn_analyzer, AnalyzerContext};
pub use tpue::TpueClient;
pub use tuner::{TunerParams, TunerSnapshot, TunerStore};
