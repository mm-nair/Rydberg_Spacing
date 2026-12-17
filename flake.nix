{
  description = "Rydberg spacing Python development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forEachSystem = nixpkgs.lib.genAttrs supportedSystems;
    in
    {
      devShells = forEachSystem (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          coreEvalPythonPackages = pythonPackages: with pythonPackages; [
            numpy
            scipy
            pytest
            matplotlib
          ];
          trainingPythonPackages = pythonPackages:
            (coreEvalPythonPackages pythonPackages)
            ++ (with pythonPackages; [
              torch
              transformers
              peft
              trl
              datasets
              accelerate
            ]);
        in
        {
          default = pkgs.mkShell {
            packages = [
              (pkgs.python3.withPackages coreEvalPythonPackages)
            ];

            shellHook = ''
              export PS1="(rydberg) $PS1"
            '';
          };

          training = pkgs.mkShell {
            packages = [
              (pkgs.python3.withPackages trainingPythonPackages)
            ];

            shellHook = ''
              export PS1="(rydberg-training) $PS1"
            '';
          };
        }
      );
    };
}