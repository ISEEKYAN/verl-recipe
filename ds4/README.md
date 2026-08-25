# DS4 image build tooling

`image.py` is a build-time-only tool for the pinned DS4 multi-architecture
container. It downloads and verifies the upstream vLLM wheel, overlays the
pinned vLLM fork, generates release/image manifests directly from Docker build
pins, and statically validates the assembled payload.

The Dockerfile clones this repository at an immutable commit and invokes the
tool from `/src/verl-recipe/ds4/image.py`. The tool is removed with `/src`
before the runtime stage and is not a runtime dependency.

## Required `verl` version

See [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt) for the exact `verl` fork and
commit embedded by this image recipe.
