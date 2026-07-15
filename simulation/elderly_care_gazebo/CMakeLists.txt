cmake_minimum_required(VERSION 3.8)
project(elderly_care_gazebo)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  launch
  worlds
  DESTINATION share/${PROJECT_NAME}
)

# models/ is optional (custom Gazebo models not yet provided)
install(DIRECTORY models DESTINATION share/${PROJECT_NAME} OPTIONAL)

ament_package()
