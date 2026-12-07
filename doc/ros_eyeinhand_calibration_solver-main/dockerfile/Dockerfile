
FROM docker.irtjv.local/dockerhub/ros:humble AS core

# ARG git_token_name

#switch apt sources to IRTJV 
RUN git clone https://dockerbot:k-S6FZdo3TNhJy2Rz9-a@gitlab.irt-jules-verne.fr/IRTJVSI/irtjv-apt.git
RUN bash irtjv-apt/change_source.sh -y

RUN sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install libunwind-14 \
    libunwind-dev \
    libgoogle-glog-dev -y

#Installing Core Dependencies 
RUN sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install xterm \
    # wget \
    # curl \
    # gdb \
    # clang \
    # build-essential \
    # g++ \
    # libgtk2.0-dev \
    # pkg-config \
    # python3-pip -y \
    ccache \
    # iputils-ping \
    nano \
    # ninja-build \
    # --reinstall mesa-utils \
    # cgroup-tools \
    # libc++-dev \
    libeigen3-dev \
    # libgflags-dev \
    # libxcb-cursor0 \
    # libatlas-base-dev \
    # libsuitesparse-dev \
    # keyboard-configuration \
    # libpcl-conversions-dev \
    ros-humble-ros-base -y
   

#Installing python Dependencies
# RUN pip3 install numpy==1.24.2 && pip3 install -U cmake --no-input Cython autowrap scipy

# install specific eigen version for ceres/sophus
RUN git clone https://gitlab.com/libeigen/eigen.git && cd eigen && git checkout c1d637433e3b3f9012b226c2c9125c494b470ae6 && mkdir build-eigen && cd build-eigen && cmake .. -DEIGEN_DEFAULT_TO_ROW_MAJOR=$ROW_MAJOR_DEFAULT && sudo make install && cd ../..

# add Ceres
RUN git clone https://ceres-solver.googlesource.com/ceres-solver ceres-solver && cd ceres-solver && git reset --hard 6a74af202d83cf31811ea17dc66c74d03b89d79e && mkdir build && cd build && ccache -s && cmake -DMINIGLOG=On -DCMAKE_CXX_COMPILER_LAUNCHER=ccache .. && make -j8 && sudo make install && cd ../..

# add Sophus
# RUN cmake --version
# RUN git clone https://github.com/strasdat/Sophus.git && cd Sophus && mkdir build && cd build && cmake .. && sudo make install && cd ../..

# add OpenCV
# <====================== continue HERE!

# nvidia-container-runtime
# ENV NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-all}
# ENV NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:+$NVIDIA_DRIVER_CAPABILITIES,}graphics

#Preparing and Personnalizing the workspace
RUN echo 'source /home/devel/ros_ws/install/setup.bash \n'\
	'export GIT_EDITOR=nano\n'\
	'export IGN_GAZEBO_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib/ \n'\
	'source /opt/ros/humble/setup.bash \n' \
	"source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash\n"\
        "source /opt/ros/humble/share/ros2cli/ros2cli.bash \n"\
        "export EDITOR='nano'\n" \
        "alias python=python3 \n "\
        >> ~/.bashrc

COPY entrypoint.sh /tmp/entrypoint.sh
RUN sudo chmod +x /tmp/entrypoint.sh
ENTRYPOINT ["/tmp/entrypoint.sh"]
CMD ["/bin/bash"]


