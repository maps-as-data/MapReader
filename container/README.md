# MapReader container image

A multi-stage image for running MapReader with Docker or Podman, including
Podman-HPC on [Isambard-AI](https://docs.isambard.ac.uk/specs/#system-specifications-isambard-ai-phase-1).

- Based on `python:3.12-slim-trixie`. The build toolchain stays in the builder
  stage, so the runtime image only holds the virtualenv and a few shared libraries.
- MapReader is installed from **this checkout**, not from PyPI or GitHub, so the
  image matches the code you built it from.
- PyTorch comes from the PyTorch wheel index you choose (CPU by default). The
  CUDA runtime ships inside the GPU wheels, so no CUDA base image is needed.
- The container runs as an unprivileged `mapreader` user (UID 1000), with `tini`
  as PID 1 so that signals and child processes are handled properly.

## Build

Always build from the **repository root**, because the build context has to
contain the MapReader source:

```bash
docker build -f container/Dockerfile \
  --build-arg MAPREADER_VERSION="$(python3 -c 'import versioneer; print(versioneer.get_version())' 2>/dev/null)" \
  -t mapreader .
```

Only the files listed in `container/Dockerfile.dockerignore` are sent to the
build. Docker (BuildKit) and recent Podman read it because it sits next to the
Dockerfile.

`MAPREADER_VERSION` is optional. The `.git` directory is not sent to the build,
so without this argument the package reports version `0+unknown`.

### GPU (NVIDIA)

Point `TORCH_INDEX_URL` at a CUDA wheel index that matches your driver:

```bash
docker build -f container/Dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  -t mapreader:cu128 .
```

The same command works on `aarch64` hosts, such as Isambard-AI's GH200 nodes.

### Text spotting

The `text` target adds the text-spotting stack from `text-requirements.txt`
(detectron2, DeepSolo, DPText-DETR, MapTextPipeline). Building it compiles
detectron2, which takes a while and needs a few GB of RAM:

```bash
docker build -f container/Dockerfile --target text -t mapreader:text .
```

### Build arguments

| Argument            | Default                                  | Purpose                                     |
| ------------------- | ---------------------------------------- | ------------------------------------------- |
| `PYTHON_VERSION`    | `3.12`                                   | Python version of the base image            |
| `TORCH_INDEX_URL`   | `https://download.pytorch.org/whl/cpu`   | Where torch/torchvision come from           |
| `MAPREADER_VERSION` | `0+unknown`                              | PEP 440 version stamped on the package      |
| `USER_UID`/`USER_GID` | `1000`                                 | UID/GID of the in-container user            |

## Run

An interactive shell, with the current directory mounted as `/workspace`:

```bash
docker run -it --rm -v "$PWD:/workspace" mapreader
```

JupyterLab:

```bash
docker run -it --rm -p 8888:8888 -v "$PWD:/workspace" mapreader \
  jupyter lab --ip=0.0.0.0 --no-browser
```

Add `--gpus all` (Docker) or `--device nvidia.com/gpu=all` (Podman with CDI)
for a GPU build.

### File permissions on mounted directories

Whether the container can write to a bind mount depends on how your runtime
maps users:

| Runtime                         | Add this flag                         |
| ------------------------------- | ------------------------------------- |
| Docker (rootful)                | `--user "$(id -u):$(id -g)"`          |
| Docker (rootless)               | `--user 0:0` (container root = you)   |
| Podman / Podman-HPC (rootless)  | `--userns=keep-id`                    |

With any of these, files written inside the container belong to your host user.

## Check the image

`smoke_test.py` imports the dependency stack. It also exercises GDAL, PROJ and a
small torch forward pass:

```bash
docker run --rm -v "$PWD/container/smoke_test.py:/tmp/smoke_test.py:ro" \
  mapreader python /tmp/smoke_test.py
```

Pass `--text` for the `text` image. The script exits non-zero if any check fails.

## Isambard-AI (Podman-HPC)

1. Read up on [Podman-HPC at Isambard](https://docs.isambard.ac.uk/user-documentation/guides/containers/podman-hpc/).
2. Clone the repository and build from its root:

   ```bash
   git clone https://github.com/maps-as-data/MapReader.git
   cd MapReader
   podman-hpc build -f container/Dockerfile \
     --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
     -t mapreader .
   ```

3. Migrate the image to the shared filesystem, so compute nodes can use it:

   ```bash
   podman-hpc migrate mapreader:latest
   ```

4. Run it from an interactive GPU allocation:

   ```bash
   srun --gres=gpu:1 -A <project> --time 1:00:00 --pty /bin/bash
   podman-hpc run -it --rm --gpu --userns=keep-id \
     -v "$PWD:/workspace" localhost/mapreader:latest
   ```

   In a batch job, use the same `podman-hpc run` line, with your command in
   place of the shell.
