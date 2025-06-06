{
  description = "Slugbot development environments";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        python-base = pkgs.python311.withPackages (ps: [
          ps.numpy
          ps.scipy
          ps.matplotlib
        ]);
        stable-audio = pkgs.python311.withPackages (ps: [
          ps.numpy
          ps.scipy
          ps.matplotlib
          ps.torch
          ps.torchaudio
          ps.einops
          ps."stable-audio-tools"
        ]);
      in rec {
        packages.slugbot = pkgs.stdenv.mkDerivation {
          pname = "slugbot";
          version = "0.1.0";
          src = ./.;

          nativeBuildInputs = [ pkgs.go ];

          buildPhase = ''
            export GO111MODULE=on
            export GOCACHE=$PWD/.cache
            export GOPATH=$PWD/.gopath

            go mod download
            go build -o slugbot ./cmd/slugbot/main.go
          '';

          installPhase = ''
            mkdir -p $out/bin
            cp slugbot $out/bin
          '';
        };

        slugbot = packages.slugbot;

        packages.dockerImage = pkgs.dockerTools.buildImage {
          name = "slugbot";
          tag = "latest";
          contents = [ self.packages.${system}.slugbot ];
          config.Cmd = [ "slugbot" ];
        };

        dockerImage = packages.dockerImage;

        devShells.default = pkgs.mkShell {
          packages = [ pkgs.go_1_24 pkgs.git ];
          shellHook = "echo 'go development shell'";
        };

        devShells.general-dsp = pkgs.mkShell {
          packages = [ python-base ];
          shellHook = "echo 'general DSP shell'";
        };

        devShells.stable-audio = pkgs.mkShell {
          packages = [ stable-audio ];
          shellHook = "echo 'stable audio shell'";
        };
      });
}
