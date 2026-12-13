// SPDX-License-Identifier: LGPL-3.0-or-later
fn main() {
    println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/librdna4_air2spirv.dylib");
}
