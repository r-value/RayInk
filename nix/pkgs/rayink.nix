{
  lib,
  rustPlatform,
  versionCheckHook,
}:
let
  cli = (lib.importTOML ../../crates/rayink-cli/Cargo.toml).package;
in
rustPlatform.buildRustPackage {
  pname = "rayink";
  inherit (cli) version;

  src = lib.fileset.toSource {
    root = ../..;
    fileset = lib.fileset.unions [
      ../../Cargo.toml
      ../../Cargo.lock
      ../../crates
    ];
  };

  cargoLock.lockFile = ../../Cargo.lock;
  cargoBuildFlags = [
    "--package"
    cli.name
  ];
  cargoTestFlags = [ "--workspace" ];

  nativeInstallCheckInputs = [ versionCheckHook ];
  doInstallCheck = true;

  meta = {
    inherit (cli) description;
    homepage = cli.repository;
    license = lib.licenses.mit;
    mainProgram = "rayink";
  };
}
