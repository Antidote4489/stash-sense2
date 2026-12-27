{
  description = "stash-sense2 dev environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      forAllSystems = nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ];
    in {
      devShells = forAllSystems (system:
        let pkgs = nixpkgs.legacyPackages.${system};
        in {
          # Python packages come from requirements*.txt via .venv, which pins
          # versions nixpkgs doesn't carry (numpy<2, onnx<1.18, usearch<2.25)
          default = pkgs.mkShell {
            packages = with pkgs; [
              python311 # same version as the Docker images and CI
              ffmpeg
              gnumake
              nodejs # `node --check` for plugin/*.js
            ];

            # Prebuilt wheels (numpy, onnxruntime, opencv) link against these
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
          };
        });
    };
}
