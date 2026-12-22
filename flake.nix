{
  description = "RayInk Blu-ray diffraction artwork CLI (pure Rust)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    {
      self,
      nixpkgs,
    }:
    let
      forSystems = nixpkgs.lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
    in
    {
      overlays.default = import ./nix/overlay.nix;

      packages = forSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ self.overlays.default ];
          };
        in
        {
          inherit (pkgs) rayink;
          default = pkgs.rayink;
        }
      );

      checks = forSystems (system: {
        inherit (self.packages.${system}) rayink;
      });
    };
}
