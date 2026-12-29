//! VISTRUM3D: explicit Lagrangian finite-volume solver for geomechanics,
//! with GPU (CUDA) and multi-node (MPI) execution.

pub mod checkpoint;
pub mod comm;
pub mod contact;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod device;
#[cfg(feature = "server")]
pub mod edit;
pub mod gmsh;
#[cfg(feature = "server")]
pub mod mcp;
pub mod mesh;
pub mod model;
pub mod output;
pub mod partition;
pub mod script;
#[cfg(feature = "server")]
pub mod server;
pub mod sketch;
pub mod solver;
pub mod structure;
pub mod vtu;
