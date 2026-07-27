from glob import glob
from setuptools import setup


package_name = 'yopo_planner'

setup(
    name=package_name,
    version='0.1.0',
    packages=['config', 'policy', 'policy.models'],
    py_modules=['test_yopo_ros', 'runtime_contracts'],
    package_data={'config': ['traj_opt.yaml']},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='YOPO integrator',
    maintainer_email='maintainer@example.com',
    description='ROS 2 runtime wrapper for the official YOPO-Simple planner.',
    license='BSD-3-Clause',
    entry_points={
        'console_scripts': [
            'yopo_node = test_yopo_ros:main',
        ],
    },
    tests_require=['pytest'],
)
