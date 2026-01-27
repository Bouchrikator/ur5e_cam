# ROS Noetic on Ubuntu 20.04 for UR5e IBVS Project
FROM osrf/ros:noetic-desktop-full

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=noetic

# Install additional dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-catkin-tools \
    ros-noetic-gazebo-ros-pkgs \
    ros-noetic-gazebo-ros-control \
    ros-noetic-joint-state-controller \
    ros-noetic-effort-controllers \
    ros-noetic-position-controllers \
    ros-noetic-velocity-controllers \
    ros-noetic-joint-trajectory-controller \
    ros-noetic-moveit \
    ros-noetic-ur-gazebo \
    ros-noetic-ur-description \
    ros-noetic-ur-msgs \
    ros-noetic-cv-bridge \
    ros-noetic-image-transport \
    ros-noetic-visp \
    ros-noetic-visp-bridge \
    ros-noetic-visp-tracker \
    ros-noetic-tf2-geometry-msgs \
    git \
    vim \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip3 install \
    numpy \
    opencv-python \
    scipy \
    matplotlib

# Create catkin workspace
RUN mkdir -p /catkin_ws/src
WORKDIR /catkin_ws

# Copy workspace source files
COPY src/ /catkin_ws/src/
COPY launch/ /catkin_ws/launch/

# Build the workspace
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && \
    cd /catkin_ws && \
    catkin_make"

# Setup entrypoint
COPY docker/ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh

# Source the workspace in bashrc
RUN echo "source /opt/ros/noetic/setup.bash" >> ~/.bashrc && \
    echo "source /catkin_ws/devel/setup.bash" >> ~/.bashrc

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
