"""Both RealSense cameras of the robot cell (no recorder), launched by path: no ROS package is needed.

    ros2 launch bridge/cameras.launch.py config:=configs/cell/cameras.yaml

(hacs real side starts it with the cell's cameras.yaml.)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def _nodes(context):
    config_path = LaunchConfiguration('config').perform(context)
    with open(config_path) as stream:
        config = yaml.safe_load(stream)
    camera = config.get('camera', {})
    profile = '%d,%d,%d' % (camera.get('width', 640), camera.get('height', 480), camera.get('fps', 30))
    depth = bool(camera.get('depth', True))
    imu = bool(camera.get('imu', False))
    initial_reset = bool(camera.get('initial_reset', True))
    nodes = []
    for entry in config['cameras']:
        name = str(entry['name'])
        nodes.append(Node(
            package='realsense2_camera',
            executable='realsense2_camera_node',
            namespace='cameras',
            name=name,
            output='screen',
            parameters=[{
                'serial_no': ParameterValue(str(entry['serial']), value_type=str),
                'camera_name': name,
                'enable_color': True,
                'rgb_camera.color_profile': profile,
                'enable_depth': depth,
                'depth_module.depth_profile': profile,
                'align_depth.enable': depth,
                'enable_sync': True,  # color and depth frames of one camera share a timestamp
                'enable_infra1': False,
                'enable_infra2': False,
                'enable_gyro': imu,
                'enable_accel': imu,
                'unite_imu_method': 2 if imu else 0,  # one /imu topic, linear interpolation
                'pointcloud.enable': False,
                'initial_reset': initial_reset,  # hardware reset at start: clears stuck streams
                'publish_tf': True,
            }],
        ))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', description='the cameras settings file (configs/cell/cameras.yaml)'),
        OpaqueFunction(function=_nodes),
    ])
