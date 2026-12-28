fn main() {
    println!("cargo::rustc-check-cfg=cfg(metal)");
    let target = |key: &str| std::env::var(key).unwrap_or_default();
    // The fast path needs an Apple GPU. Everything else uses FFmpeg alone.
    if target("CARGO_CFG_TARGET_OS") != "macos" || target("CARGO_CFG_TARGET_ARCH") != "aarch64" {
        return;
    }
    println!("cargo::rustc-cfg=metal");
    println!("cargo::rerun-if-changed=src/metal/engine.m");
    cc::Build::new()
        .file("src/metal/engine.m")
        .flag("-fobjc-arc")
        .flag("-Wno-unused-parameter")
        .flag("-mmacosx-version-min=13.0")
        .compile("steadyr_metal");
    for framework in [
        "AVFoundation",
        "CoreMedia",
        "CoreVideo",
        "Foundation",
        "Metal",
        "VideoToolbox",
    ] {
        println!("cargo::rustc-link-lib=framework={framework}");
    }
}
