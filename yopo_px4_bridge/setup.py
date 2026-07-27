from glob import glob
from setuptools import setup


package_name = 'yopo_px4_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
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
    description='Low-speed position-only YOPO to PX4 bridge.',
    license='BSD-3-Clause',
    entry_points={
        'console_scripts': [
            'low_speed_position_bridge = yopo_px4_bridge.node:main',
        ],
    },
    tests_require=['pytest'],
)
