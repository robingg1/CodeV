# Scene runtime

`proxy_scene` contains the world, rig and motion modules adapted from Code World Model on 2026-10-26. Scene code imports them with `from proxy_scene import world, rig, motion`.

The Three.js backend uses these modules directly. The optional Cycles backend invokes the upstream renderer from a separate Code World Model installation.

Upstream file checksums before the package rename (SHA-256):

| File | SHA-256 |
| --- | --- |
| world.py | 0a442f2dfce50a921496347e287f73de8388f2e9167c1d812749f2f1c5ed0d4a |
| rig.py | 22eded0a948616c8f7320aaf488ab2cf070f8d84440f88bc5fd0b65f888c30fb |
| motion.py | 4670a35a13c8edc300b249f9c1e6f90152b3079aae1b371aa2342250c667830f |
