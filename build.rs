fn main() {
    println!("cargo:rerun-if-changed=kernels/physics.h");
    println!("cargo:rerun-if-changed=kernels/cpu.cpp");
    // The web interface is embedded from ui/dist (built with `npm run build`).
    println!("cargo:rerun-if-changed=ui/dist");
    cc::Build::new()
        .cpp(true)
        .file("kernels/cpu.cpp")
        .opt_level(3)
        // No fused multiply-add, so CPU results match `--exact` GPU runs.
        .flag_if_supported("-ffp-contract=off")
        .compile("vistrum_cpu");
}
