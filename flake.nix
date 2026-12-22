{
  description = "TARS-mini: a walking Interstellar-inspired robot with a Gemini brain";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };

      # Everything the simulator, the Gemini bridge and the firmware
      # tooling need, pinned in one place.
      python = pkgs.python312;
      py = python.withPackages (ps: with ps; [
        # simulation
        numpy
        scipy
        matplotlib
        mujoco
        pybullet
        # gemini bridge (REST + Live websocket)
        requests
        websockets
        # robot I/O
        pyserial
      ]);
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          py
          pkgs.uv
          pkgs.nodejs
          pkgs.ffmpeg
          pkgs.jq
          pkgs.git
        ];

        shellHook = ''
          export TARS_ROOT="$(pwd)"
          export PYTHONPATH="$TARS_ROOT/tars${PYTHONPATH:+:$PYTHONPATH}"
          echo "TARS-mini dev shell"
          echo "  sim:    python tars/sim/tars_sim.py --help"
          echo "  brain:  python tars/brain/gemini_live.py --help"
          echo "  no API key yet? everything runs with --mock"
        '';
      };
    };
}
