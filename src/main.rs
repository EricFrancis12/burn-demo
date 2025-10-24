#![recursion_limit = "256"]
mod data;
mod inference;
mod model;
mod training;

use burn::{
    backend::{Autodiff, NdArray},
    data::dataset::{Dataset, vision::MnistDataset},
    optim::AdamConfig,
};

use crate::{model::ModelConfig, training::TrainingConfig};

fn main() {
    type MyBackend = NdArray<f32>;
    type MyAutodiffBackend = Autodiff<MyBackend>;

    let device = Default::default();
    let artifact_dir = "artifact";

    training::train::<MyAutodiffBackend>(
        artifact_dir,
        TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new()),
        device,
    );

    inference::infer::<MyBackend>(artifact_dir, device, MnistDataset::test().get(42).unwrap());
}
