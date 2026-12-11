//! StreamVC inference in Rust: models trained with the Python project, run
//! offline or in real time (batch 1, CPU).

pub mod audio;
pub mod engine;
pub mod live;
pub mod model;
pub mod pitch;
pub mod resample;
pub mod tensor;
pub mod weights;
