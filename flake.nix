# flake.nix
{
  description = "CUDA + Rust analyzer for Riemann zeta zeros";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          cudaSupport = true;
        };
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        nativeBuildInputs = with pkgs; [
          rustc
          cargo
          gcc
          pkg-config
          cudaPackages.cudatoolkit
        ];

        buildInputs = with pkgs; [
          cudaPackages.cuda_cudart
        ];

        shellHook = ''
          export CUDA_PATH="${pkgs.cudaPackages.cudatoolkit}"
          export LD_LIBRARY_PATH=".:/run/opengl-driver/lib:${pkgs.cudaPackages.cuda_cudart}/lib:${pkgs.cudaPackages.cudatoolkit}/lib:$LD_LIBRARY_PATH"
          echo "=== Окружение Rust + CUDA (sm_80) готово ==="
          echo "Триумф"
        '';
      };
    };
}
