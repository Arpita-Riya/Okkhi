"""
Launch okkhi stereo driver + static TFs.

Frames (datasheet drawing: lens centres 85.00 mm apart, symmetric on the
100 mm module):
  okkhi_link                (module centre, x fwd, y left, z up)
  okkhi_left_link           y = +baseline/2
  okkhi_right_link          y = -baseline/2
  okkhi_*_optical_frame     z fwd, x right, y down
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('okkhi')
    cfg = os.path.join(share, 'config', 'okkhi.yaml')
    baseline = LaunchConfiguration('baseline')
    half = PythonExpression([baseline, ' / 2.0'])
    neg_half = PythonExpression(['-', baseline, ' / 2.0'])

    def tf(name, args):
        return Node(package='tf2_ros', executable='static_transform_publisher',
                    name=name, output='log', arguments=args)

    # optical rotation: yaw -pi/2, roll -pi/2
    optical = ['--yaw', '-1.5707963', '--pitch', '0', '--roll', '-1.5707963']
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=cfg),
        DeclareLaunchArgument('namespace', default_value='okkhi'),
        DeclareLaunchArgument('baseline', default_value='0.085',
                              description='lens spacing [m], datasheet 85.00 mm'),
        Node(package='okkhi', executable='stereo_node', name='okkhi_stereo',
             namespace=LaunchConfiguration('namespace'),
             parameters=[LaunchConfiguration('params_file')], output='screen'),
        tf('okkhi_left_tf', ['--y', half, '--frame-id', 'okkhi_link',
                             '--child-frame-id', 'okkhi_left_link']),
        tf('okkhi_right_tf', ['--y', neg_half, '--frame-id', 'okkhi_link',
                              '--child-frame-id', 'okkhi_right_link']),
        tf('okkhi_left_opt_tf', optical + ['--frame-id', 'okkhi_left_link',
                                           '--child-frame-id',
                                           'okkhi_left_optical_frame']),
        tf('okkhi_right_opt_tf', optical + ['--frame-id', 'okkhi_right_link',
                                            '--child-frame-id',
                                            'okkhi_right_optical_frame']),
    ])
