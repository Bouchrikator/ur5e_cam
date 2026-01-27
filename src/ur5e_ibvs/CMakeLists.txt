cmake_minimum_required(VERSION 3.0.2)
project(ur5e_ibvs)

add_compile_options(-std=c++17)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  geometry_msgs
  std_srvs
  image_transport
  cv_bridge
  visp_bridge
  apriltag_ros
  tf2_ros
  tf2_geometry_msgs
)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(VISP REQUIRED COMPONENTS visp_core visp_imgproc visp_visual_features visp_vs)

catkin_package(
  CATKIN_DEPENDS
    roscpp
    sensor_msgs
    geometry_msgs
    std_srvs
    image_transport
    cv_bridge
    visp_bridge
    apriltag_ros
    tf2_ros
    tf2_geometry_msgs
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${VISP_INCLUDE_DIRS}
)

# IBVS node (Image-Based Visual Servoing) - uses ViSP vpServo
add_executable(ur5e_ibvs_node src/ur5e_ibvs_node.cpp)

target_link_libraries(ur5e_ibvs_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
)

# PBVS node (Position-Based Visual Servoing)
add_executable(ur5e_pbvs_node src/ur5e_pbvs_node.cpp)

target_link_libraries(ur5e_pbvs_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# Hybrid VS node (2½D Visual Servoing - combines IBVS + PBVS)
add_executable(ur5e_hybrid_vs_node src/ur5e_hybrid_vs_node.cpp)

target_link_libraries(ur5e_hybrid_vs_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# Full IBVS node with proper interaction matrix computation
add_executable(ur5e_ibvs_full_node src/ur5e_ibvs_full_node.cpp)

target_link_libraries(ur5e_ibvs_full_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# 4-Point IBVS node with corner detection
add_executable(ur5e_ibvs_4point_node src/ur5e_ibvs_4point_node.cpp)

target_link_libraries(ur5e_ibvs_4point_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# ViSP-based 4-Point IBVS node (using ViSP visual servoing classes)
add_executable(ur5e_ibvs_visp_node src/ur5e_ibvs_visp_node.cpp)

target_link_libraries(ur5e_ibvs_visp_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
)

# Simple IBVS node following ViSP tutorial (uses visp_tracker pose)
add_executable(ur5e_ibvs_simple_node src/ur5e_ibvs_simple_node.cpp)

target_link_libraries(ur5e_ibvs_simple_node
  ${catkin_LIBRARIES}
  ${VISP_LIBRARIES}
)

# AprilTag-based 4-Point IBVS node (uses apriltag_ros for asymmetric marker detection)
add_executable(ur5e_ibvs_apriltag_node src/ur5e_ibvs_apriltag_node.cpp)

target_link_libraries(ur5e_ibvs_apriltag_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# D435 IBVS node with real depth from RGB-D camera
add_executable(ur5e_ibvs_d435_node src/ur5e_ibvs_d435_node.cpp)

target_link_libraries(ur5e_ibvs_d435_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${EIGEN3_LIBRARIES}
)

# AprilTag IBVS node with proper TF2 transform and teach-by-showing (ViSP-style)
add_executable(ur5e_apriltag_ibvs_node src/ur5e_apriltag_ibvs_node.cpp)

target_link_libraries(ur5e_apriltag_ibvs_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# ViSP-based IBVS node using vpServo (following official ViSP tutorial)
add_executable(ur5e_visp_ibvs_node src/ur5e_visp_ibvs_node.cpp)

target_link_libraries(ur5e_visp_ibvs_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
)

# TS-IBVS node (Takagi-Sugeno Fuzzy IBVS with adaptive gain scheduling)
# Based on Bueno-Lopez et al. (2012) "Fuzzy vs Non-fuzzy in 2D Visual Servoing"
add_executable(ur5e_ts_ibvs_node src/ur5e_ts_ibvs_node.cpp)

target_link_libraries(ur5e_ts_ibvs_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
)
