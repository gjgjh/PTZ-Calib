# PTZ-Calib (ICRA 2025): PTZ-IBA offline calibration + PTZ-Reloc online relocalization.
#
# Ubuntu 20.04 / g++ 9.4 as in the README. Ceres 1.14, Eigen 3.3.7 and glog come from apt
# (same versions as install_deps.sh); OpenCV 4.5.3 is built from source (apt has 4.2, the
# CMake files require >= 4.3) with only the modules the code uses.
#
# Build:   docker build -t ptz-calib .
#          docker build --build-arg JOBS=8 -t ptz-calib .        # parallel build jobs (default 3)
#
# Data:    the Synthetic + WorldCup14 subsets from the README's Google Drive link
#          (https://drive.google.com/file/d/1vc7IZJl8-vduPSp41RLDx8nm8ncxzn3b; 5.9 GB,
#          tar xzf PTZ-Calib-Datasets.tar.gz), extracted so that
#          <data>/synthetic and <data>/worldcup14 exist (the archive unpacks to data/).
#
# Run the demo (PTZ-BA offline + PTZ-Reloc online on both datasets, then the repo's eval scripts):
#          docker run --rm -v <data>:/data:ro ptz-calib
#          docker run --rm -v <data>:/data:ro ptz-calib docker/run_demo.sh synthetic    # one dataset
#          docker run --rm -v <data>:/data:ro -v <out>:/out -e OUTPUT_DIR=/out ptz-calib  # keep outputs
#
# The demo prints per-scene metrics and ends with "[demo] RESULT: PASS|FAIL".

FROM ubuntu:20.04

ARG JOBS=3
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake curl unzip ca-certificates pkg-config \
        libceres-dev libeigen3-dev libgoogle-glog-dev libgflags-dev \
        libpng-dev libjpeg-dev \
        python3 python3-pip python3-opencv python3-shapely \
    && rm -rf /var/lib/apt/lists/*

# eval_synthetic.py needs Rotation.from_matrix (SciPy >= 1.4; focal ships 1.3.3)
RUN pip3 install --no-cache-dir numpy==1.24.4 scipy==1.10.1

# OpenCV 4.5.3 (shared; install_deps.sh builds it static), only the modules PTZ-Calib needs
RUN curl -fsSL -o /tmp/opencv.zip https://github.com/opencv/opencv/archive/refs/tags/4.5.3.zip \
    && unzip -qq /tmp/opencv.zip -d /tmp && rm /tmp/opencv.zip \
    && cmake -S /tmp/opencv-4.5.3 -B /tmp/opencv-build \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DBUILD_SHARED_LIBS=ON -DBUILD_LIST=core,imgproc,imgcodecs,calib3d,features2d,flann,highgui \
        -DBUILD_DOCS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python2=OFF \
        -DBUILD_opencv_python3=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_TESTS=OFF \
        -DENABLE_PRECOMPILED_HEADERS=OFF -DWITH_IPP=OFF -DWITH_EIGEN=OFF -DWITH_LAPACK=OFF \
        -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_OPENEXR=OFF \
        -DWITH_PROTOBUF=OFF -DBUILD_PROTOBUF=OFF -DWITH_QUIRC=OFF -DWITH_ADE=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF \
    && cmake --build /tmp/opencv-build -j"${JOBS}" --target install \
    && ldconfig && rm -rf /tmp/opencv-4.5.3 /tmp/opencv-build

COPY . /ptz-calib
WORKDIR /ptz-calib

# Header-only deps fetched by install_deps.sh (nlohmann-json 3.9.1, plog 1.1.5) into 3rdparty/
RUN mkdir -p 3rdparty \
    && curl -fsSL -o /tmp/json.zip https://github.com/nlohmann/json/archive/refs/tags/v3.9.1.zip \
    && curl -fsSL -o /tmp/plog.zip https://github.com/SergiusTheBest/plog/archive/refs/tags/1.1.5.zip \
    && unzip -qq /tmp/json.zip -d 3rdparty && unzip -qq /tmp/plog.zip -d 3rdparty \
    && rm /tmp/json.zip /tmp/plog.zip

# Same configuration as build.sh, installing run_ptz_ba / run_ptz_reloc into install/bin
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/ptz-calib/install \
    && cmake --build build -j"${JOBS}" --target install \
    && chmod +x docker/run_demo.sh

RUN useradd -m -u 1000 ptz
USER ptz

CMD ["docker/run_demo.sh"]
