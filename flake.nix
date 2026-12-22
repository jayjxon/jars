{
  description = "TARS-mini: a walking Interstellar-inspired robot with a Gemini brain";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };

      python = pkgs.python312;

      # Shared by every shell.
      commonPackages = [ pkgs.git pkgs.jq pkgs.ffmpeg ];

      # Brain only: talk to Gemini/MCP and the serial port.
      brainPackages = ps: with ps; [ requests websockets pyserial ];

      # Simulation adds the physics and plotting stack.
      simPackages = ps: with ps; [ numpy scipy matplotlib mujoco pybullet ];

      mkShell = { packages, hook ? "" }: pkgs.mkShell {
        packages = commonPackages ++ packages;
        shellHook = ''
          export TARS_ROOT="$(pwd)"
          export PYTHONPATH="$TARS_ROOT/tars${PYTHONPATH:+:$PYTHONPATH}"
          ${hook}
        '';
      };
    in
    {
      devShells.${system} = {
        # Everything: nix develop
        default = mkShell {
          packages = [
            (python.withPackages (ps: brainPackages ps ++ simPackages ps))
            pkgs.uv
            pkgs.nodejs
          ];
          hook = ''
            echo "TARS-mini dev shell"
            echo "  sim:    python tars/sim/tars_sim.py --help"
            echo "  brain:  python tars/brain/gemini_live.py --help"
            echo "  no API key yet? everything runs with --mock"
          '';
        };

        # Physics only: nix develop .#sim
        sim = mkShell {
          packages = [ (python.withPackages simPackages) pkgs.uv ];
          hook = ''
            echo "TARS-mini sim shell  (python tars/sim/tars_sim.py --help)"
          '';
        };

        # AI/MCP only: nix develop .#brain
        brain = mkShell {
          packages = [ (python.withPackages brainPackages) pkgs.uv ];
          hook = ''
            echo "TARS-mini brain shell  (python tars/brain/gemini_live.py --help)"
          '';
        };
      };
    };
}
