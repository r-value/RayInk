{
  lib,
  rustPlatform,
}:
let
  cargoToml = builtins.fromTOML (builtins.readFile ../../crates/rayink-cli/Cargo.toml);
in
rustPlatform.buildRustPackage {
  pname = "rayink";
  inherit (cargoToml.package) version;

  src = lib.fileset.toSource {
    root = ../..;
    fileset = lib.fileset.unions [
      ../../Cargo.toml
      ../../Cargo.lock
      ../../crates
    ];
  };

  cargoLock.lockFile = ../../Cargo.lock;
  cargoBuildFlags = [ "-p" "rayink-cli" ];
  cargoTestFlags = [ "--workspace" ];

  meta = {
    description = "Paint full-color and monochrome diffraction artwork onto standard Blu-ray discs using ordinary user data.";
    homepage = "https://github.com/rvalue/RayInk";
    license = lib.licenses.mit;
    mainProgram = "rayink";
  };
}
