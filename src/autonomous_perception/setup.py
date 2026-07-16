from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'autonomous_perception'

def generate_data_files():
    data_files = [
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]
    
    # Simple globs for flat directories
    data_files.append((os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')))
    data_files.append((os.path.join('share', package_name, 'urdf'), glob('urdf/*')))
    data_files.append((os.path.join('share', package_name, 'config'), glob('config/*')))
    data_files.append((os.path.join('share', package_name, 'rviz'), glob('rviz/*')))
    
    # For nested directories like models, meshes, and worlds
    for directory in ['models', 'meshes', 'worlds']:
        for root, dirs, files in os.walk(directory):
            file_paths = []
            for f in files:
                file_paths.append(os.path.join(root, f))
            if file_paths:
                # Get the relative path for the share destination
                data_files.append((os.path.join('share', package_name, root), file_paths))
                
    return data_files

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(),
    data_files=generate_data_files(),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@todo.todo',
    description='Consolidated autonomous perception and simulation package.',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'multi_model_tracking_deepsort = autonomous_perception.detection.multi_model_tracking_deepsort:main',
            'BEVv2 = autonomous_perception.bev.BEVv2:main',
            'BEVv3 = autonomous_perception.bev.BEVv3:main',
            'BEVv4 = autonomous_perception.bev.BEVv4:main',
            'BEVv5 = autonomous_perception.bev.BEVv5:main',
            'evaluation_analyzer = autonomous_perception.evaluation.evaluation_analyzer:main',
        ],
    },
)
