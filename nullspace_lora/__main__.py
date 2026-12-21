"""Module entrypoint: `python -m nullspace_lora {build-data|shootout|run}`."""

from nullspace_lora.loop import main

if __name__ == "__main__":
    raise SystemExit(main())
