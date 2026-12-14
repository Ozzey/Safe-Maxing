cmake_minimum_required(VERSION 3.16...3.31)
project(sm_franka_server LANGUAGES CXX)

# The FR3's 1 kHz torque server (HACS's joint episode on the real robot; hacs real server builds and runs it).
#   cmake -S server -B server/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build server/build -j && (cd server/build && ctest --output-on-failure)
# libfranka 0.20.4 comes from ROS Humble (/opt/ros/humble); its runtime dependencies are found through an RPATH, so
# nothing needs to be sourced.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(FRANKA_ROS_PREFIX "/opt/ros/humble" CACHE PATH "Prefix of the ROS installation that provides libfranka")
option(SM_WITH_LIBFRANKA "Build the real-robot backend (requires libfranka)" ON)
list(APPEND CMAKE_PREFIX_PATH "${FRANKA_ROS_PREFIX}")

find_package(Threads REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
  set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAML_CPP_TARGET yaml-cpp)
endif()

set(HAVE_LIBFRANKA OFF)
if(SM_WITH_LIBFRANKA)
  find_package(Franka 0.20 QUIET)
  if(Franka_FOUND)
    set(HAVE_LIBFRANKA ON)
    message(STATUS "sm_franka_server: libfranka ${Franka_VERSION} found -> real-robot backend")
  else()
    message(WARNING "sm_franka_server: libfranka not found -> mock-only build")
  endif()
endif()

set(SM_WARNINGS -Wall -Wextra -Wpedantic -Wno-deprecated-declarations)

# Everything that does not need libfranka: the control law, the decision clock, the protocol, the mock.
add_library(sm_core STATIC
  src/math.cpp
  src/kinematics.cpp
  src/osc.cpp
  src/config.cpp
  src/core.cpp
  src/comm.cpp
  src/gripper.cpp
  src/mock_robot.cpp
)
target_include_directories(sm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(sm_core PUBLIC Eigen3::Eigen ${YAML_CPP_TARGET} Threads::Threads)
target_compile_options(sm_core PRIVATE ${SM_WARNINGS})

add_executable(sm_franka_server src/main.cpp)
target_link_libraries(sm_franka_server PRIVATE sm_core)
target_compile_options(sm_franka_server PRIVATE ${SM_WARNINGS})
if(HAVE_LIBFRANKA)
  target_sources(sm_franka_server PRIVATE src/real_robot.cpp)
  target_link_libraries(sm_franka_server PRIVATE Franka::Franka)
  target_compile_definitions(sm_franka_server PRIVATE SM_HAVE_LIBFRANKA)
  set(_ros_libdirs "${FRANKA_ROS_PREFIX}/lib/x86_64-linux-gnu;${FRANKA_ROS_PREFIX}/lib")
  set_target_properties(sm_franka_server PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "${_ros_libdirs}")
  target_link_options(sm_franka_server PRIVATE
    "LINKER:--disable-new-dtags"
    "LINKER:-rpath-link,${FRANKA_ROS_PREFIX}/lib/x86_64-linux-gnu"
    "LINKER:-rpath-link,${FRANKA_ROS_PREFIX}/lib")
endif()

include(CTest)
if(BUILD_TESTING)
  foreach(t osc core)
    add_executable(test_${t} tests/test_${t}.cpp)
    target_link_libraries(test_${t} PRIVATE sm_core)
    target_compile_options(test_${t} PRIVATE ${SM_WARNINGS})
    target_compile_definitions(test_${t} PRIVATE
      SM_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden.yaml"
      SM_SPEC="${CMAKE_CURRENT_SOURCE_DIR}/fr3.yaml")
    add_test(NAME ${t} COMMAND test_${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 60)
  endforeach()
endif()
