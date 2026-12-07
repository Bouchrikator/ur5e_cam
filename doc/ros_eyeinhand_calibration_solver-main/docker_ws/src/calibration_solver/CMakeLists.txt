cmake_minimum_required(VERSION 3.10)
project(calibration_solver)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(Eigen3 REQUIRED )
# find_package(OpenCV REQUIRED )
# find_package(PCL REQUIRED)
# find_package(VTK REQUIRED)
# find_package(Sophus REQUIRED)
find_package(Glog REQUIRED)
find_package(Ceres REQUIRED)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(calibration_solver_interface REQUIRED)

# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)

# Include directories
include_directories(include)
include_directories(${EIGEN3_INCLUDE_DIR})
include_directories("/usr/include/eigen3/") # Ne marche que avec ça. 

add_executable(calibration_solver_node 
  src/calibration_solver_node.cpp 
  src/eyeinhand_calibration.cpp
)

target_include_directories(calibration_solver_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(calibration_solver_node PUBLIC c_std_99 cxx_std_17)  # Require C99 and C++17

target_link_libraries(calibration_solver_node
    ${CERES_LIBRARIES}
    ${GLOG_LIBRARIES}
)


# Link libraries
ament_target_dependencies(calibration_solver_node
  rclcpp
  std_msgs
  calibration_solver_interface
  Eigen3
  Ceres
  Glog
  # Sophus
)

ament_export_dependencies(
  rclcpp
  std_msgs
  calibration_solver_interface
  Eigen3
  Ceres
  Glog
  # Sophus
)

install(TARGETS calibration_solver_node
  DESTINATION lib/${PROJECT_NAME})

  # Install other files (if needed)
install(DIRECTORY include/
DESTINATION include/
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
