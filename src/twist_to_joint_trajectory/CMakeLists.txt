cmake_minimum_required(VERSION 3.0.2)
project(twist_to_joint_trajectory)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  geometry_msgs
  sensor_msgs
  trajectory_msgs
  kdl_parser
  urdf
  tf2_ros
  tf2_geometry_msgs
)

find_package(orocos_kdl REQUIRED)
find_package(Eigen3 REQUIRED)

catkin_package()

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${orocos_kdl_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)

add_executable(twist_to_joint_trajectory_node
  src/twist_to_joint_trajectory_node.cpp
)

target_link_libraries(twist_to_joint_trajectory_node
  ${catkin_LIBRARIES}
  ${orocos_kdl_LIBRARIES}
)

catkin_install_python(PROGRAMS
  scripts/move_red_cube.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
