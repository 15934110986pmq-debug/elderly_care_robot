cmake_minimum_required(VERSION 3.8)
project(elderly_care_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  urdf
  launch
  rviz
  DESTINATION share/${PROJECT_NAME}
)

# meshes/ is optional (3D mesh assets not yet provided)
install(DIRECTORY meshes DESTINATION share/${PROJECT_NAME} OPTIONAL)

ament_package()
