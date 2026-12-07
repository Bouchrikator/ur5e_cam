cmake_minimum_required(VERSION 3.0.2)
project(ur5e_ibvs)

add_compile_options(-std=c++17)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  geometry_msgs
  std_msgs
  std_srvs
  image_transport
  cv_bridge
  visp_bridge
  apriltag_ros
  tf2_ros
  tf2_geometry_msgs
  message_generation
)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(VISP REQUIRED COMPONENTS visp_core visp_imgproc visp_visual_features visp_vs)

# Service generation for QMM-MPC solver interface
add_service_files(
  FILES
  SolveMPC.srv
)

generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS
    roscpp
    sensor_msgs
    geometry_msgs
    std_msgs
    std_srvs
    image_transport
    cv_bridge
    visp_bridge
    apriltag_ros
    tf2_ros
    tf2_geometry_msgs
    message_runtime
)

include_directories(
  include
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

# TS-PDC IBVS node with LMI-Synthesized Controller Gains
# TRUE Takagi-Sugeno PDC with stability proof (all 3 LMIs satisfied)
add_executable(ur5e_ts_pdc_node src/ur5e_ts_pdc_node.cpp)

target_link_libraries(ur5e_ts_pdc_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
)

# TS-IBVS DISCRETE node with Discrete-Time Model Builder
# Implements forward Euler discretization for MPC/LMI integration
# State-space: x(k+1) = A*x(k) + B(k)*u(k) where A=I, B(k)=T_s*L(k)
add_executable(ur5e_ts_ibvs_discrete_node src/ur5e_ts_ibvs_discrete_node.cpp)

target_link_libraries(ur5e_ts_ibvs_discrete_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
  ${EIGEN3_LIBRARIES}
)

# TS-PDC-LMI IBVS node with LMI-Designed Gains (Chaumette Reduced Error)
# Uses Chaumette's reduced error x = L_hat^+ @ e ∈ R^6 for provable stability
# Three LMI conditions guarantee quadratic Lyapunov stability
add_executable(ur5e_ts_ibvs_lmi_node src/ur5e_ts_ibvs_lmi_node.cpp)

target_link_libraries(ur5e_ts_ibvs_lmi_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
  ${EIGEN3_LIBRARIES}
)

# TS-PDC-LMI IBVS node DISCRETE-TIME (Tanaka & Wang discrete formulation)
# Discrete model: x(k+1) = x(k) + Ts*B(Z)*u(k), stability via |λ| < 1
# Discrete LMI conditions: G_ii^T P G_ii - P < 0
add_executable(ur5e_ts_ibvs_lmi_discrete_node src/ur5e_ts_ibvs_lmi_discrete_node.cpp)

target_link_libraries(ur5e_ts_ibvs_lmi_discrete_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
  ${EIGEN3_LIBRARIES}
)

# TS-PDC-LMI IBVS node DISCRETE-TIME - EYE-TO-HAND (Scene Camera)
# Chaumette 2007 eq.[6.9]: ds = -Ls * cVe * ve (sign flip from eye-in-hand)
# Fixed overview camera observing robot+target, commands sent as v_e
add_executable(ur5e_ts_ibvs_lmi_discrete_eth_node src/ur5e_ts_ibvs_lmi_discrete_eth_node.cpp)

target_link_libraries(ur5e_ts_ibvs_lmi_discrete_eth_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
  ${EIGEN3_LIBRARIES}
)

# Quasi-Min-Max MPC IBVS node (Wang 2014)
# Per-point 2D pixel errors, online LMI optimization via Python CVXPY service
# TP Model Transformation vertex matrices from offline HOSVD + NO TP model
add_executable(ur5e_qmm_ibvs_mpc_node src/ur5e_qmm_ibvs_mpc_node.cpp)

add_dependencies(ur5e_qmm_ibvs_mpc_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

target_link_libraries(ur5e_qmm_ibvs_mpc_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${VISP_LIBRARIES}
  ${EIGEN3_LIBRARIES}
)

# Install Python scripts
catkin_install_python(PROGRAMS
  scripts/qmm_mpc_solver_node.py
  scripts/tp_model_build.py
  scripts/collect_calibration_data.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
