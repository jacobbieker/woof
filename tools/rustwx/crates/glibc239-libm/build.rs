//! Refuses the opt-in by name where its sources are left out (WOOF's own code, not glibc's).

fn main() {
    println!("cargo:rerun-if-changed=src/lib.rs");
    if !std::path::Path::new("src/lib.rs").is_file() {
        eprintln!(
            "the glibc239 feature needs the opt-in glibc 2.39 libm transcription \
             (tools/rustwx/crates/glibc239-libm/src, LGPL-2.1-or-later in part), which only a source \
             checkout carries (no wheel or container image does; see NOTICE)"
        );
        std::process::exit(1);
    }
}
