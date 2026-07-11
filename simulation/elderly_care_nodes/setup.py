from setuptools import setup, find_packages

package_name = 'elderly_care_nodes'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ElderCare Team',
    maintainer_email='eldercare@example.com',
    description='ElderCare Guardian G1 - ROS2 perception and control nodes',
    license='MIT',
    entry_points={
        'console_scripts': [
            'fall_detector = elderly_care_nodes.fall_detector_node:main',
            'fire_detector = elderly_care_nodes.fire_detector_node:main',
            'alert_aggregator = elderly_care_nodes.alert_aggregator_node:main',
            'patrol_controller = elderly_care_nodes.patrol_controller_node:main',
        ],
    },
)
