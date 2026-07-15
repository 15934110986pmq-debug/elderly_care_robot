cmake_minimum_required(VERSION 3.8)
project(elderly_care_navigation)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  config
  DESTINATION share/${PROJECT_NAME}
)

# Optional directories (not yet populated)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME} OPTIONAL)
install(DIRECTORY maps DESTINATION share/${PROJECT_NAME} OPTIONAL)

ament_package()
