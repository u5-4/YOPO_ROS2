#!/usr/bin/env python3
"""Classify MAVROS Odometry.twist.linear semantics from a stopped rosbag2."""

import argparse
import math
import sqlite3

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


TOPICS = {
    'odom': '/mavros/local_position/odom',
    'local': '/mavros/local_position/velocity_local',
    'body': '/mavros/local_position/velocity_body',
}


def stamp_ns(message):
    return message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec


def vector(message, key):
    twist = message.twist.twist if key == 'odom' else message.twist
    return (twist.linear.x, twist.linear.y, twist.linear.z)


def rotate(quaternion, value):
    qx, qy, qz, qw = quaternion
    vx, vy, vz = value
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = (component / norm for component in (qx, qy, qz, qw))
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + qy * tz - qz * ty,
        vy + qw * ty + qz * tx - qx * tz,
        vz + qw * tz + qx * ty - qy * tx,
    )


def error(a, b):
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def percentile(values, quantile):
    values = sorted(values)
    if not values:
        return math.inf
    index = min(len(values) - 1, int(math.ceil(quantile * len(values))) - 1)
    return values[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('database', help='path to a stopped rosbag2 .db3 file')
    args = parser.parse_args()

    connection = sqlite3.connect(f'file:{args.database}?mode=ro', uri=True)
    connection.execute('PRAGMA query_only=ON')
    placeholders = ','.join('?' for _ in TOPICS)
    query = f'''SELECT topics.name, topics.type, messages.data
                FROM messages JOIN topics ON messages.topic_id = topics.id
                WHERE topics.name IN ({placeholders})
                ORDER BY messages.timestamp'''
    classes = {}
    samples = {key: {} for key in TOPICS}
    reverse = {topic: key for key, topic in TOPICS.items()}
    for topic, type_name, serialized in connection.execute(
            query, tuple(TOPICS.values())):
        if type_name not in classes:
            classes[type_name] = get_message(type_name)
        message = deserialize_message(bytes(serialized), classes[type_name])
        key = reverse[topic]
        sample = {'velocity': vector(message, key)}
        if key == 'odom':
            q = message.pose.pose.orientation
            sample['quaternion'] = (q.x, q.y, q.z, q.w)
            sample['parent_frame'] = message.header.frame_id
            sample['child_frame'] = message.child_frame_id
        samples[key][stamp_ns(message)] = sample
    connection.close()

    common = set(samples['odom']) & set(samples['local']) & set(samples['body'])
    if len(common) < 20:
        raise SystemExit('[FAIL] fewer than 20 exact-stamp velocity triplets')

    odom_local = []
    odom_body = []
    rotated_body_local = []
    excitation = []
    for stamp in common:
        odom = samples['odom'][stamp]
        local = samples['local'][stamp]['velocity']
        body = samples['body'][stamp]['velocity']
        odom_local.append(error(odom['velocity'], local))
        odom_body.append(error(odom['velocity'], body))
        rotated_body_local.append(error(rotate(odom['quaternion'], body), local))
        excitation.append(max(error(local, (0.0, 0.0, 0.0)),
                              error(body, (0.0, 0.0, 0.0))))

    local_p95 = percentile(odom_local, 0.95)
    body_p95 = percentile(odom_body, 0.95)
    rotated_p95 = percentile(rotated_body_local, 0.95)
    excitation_p95 = percentile(excitation, 0.95)
    parent_frames = sorted({sample['parent_frame'] for sample in samples['odom'].values()})
    child_frames = sorted({sample['child_frame'] for sample in samples['odom'].values()})
    print(f'exact_stamp_triplets={len(common)}')
    print(f'odom_parent_frames={parent_frames}')
    print(f'odom_child_frames={child_frames}')
    print(f'velocity_excitation_p95_mps={excitation_p95:.6f}')
    print(f'odom_vs_velocity_local_error_p95_mps={local_p95:.9f}')
    print(f'odom_vs_velocity_body_error_p95_mps={body_p95:.9f}')
    print(f'rotated_body_vs_local_error_p95_mps={rotated_p95:.9f}')

    tolerance = 1.0e-4
    if excitation_p95 < 0.05:
        print('ODOM_PROFILE=AMBIGUOUS_INSUFFICIENT_MOTION')
        raise SystemExit(2)
    if local_p95 <= tolerance and body_p95 > tolerance * 10.0:
        print('ODOM_PROFILE=mavros_local_position_2_14_world_velocity')
        return
    if body_p95 <= tolerance and local_p95 > tolerance * 10.0:
        print('ODOM_PROFILE=standard_odometry_child_velocity')
        return
    print('ODOM_PROFILE=AMBIGUOUS')
    raise SystemExit(2)


if __name__ == '__main__':
    main()
