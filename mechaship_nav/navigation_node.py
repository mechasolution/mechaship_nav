"""
YOLO 타겟 추종과 LiDAR 장애물 회피 예제 노드.

[모드 변경 우선순위]
1. stop: 전방 장애물이 stop_distance보다 가깝거나 LiDAR scan이 오래된 경우
2. avoid: 전방 장애물이 obstacle_distance보다 가까운 경우
3. track: target_label과 같은 YOLO detection이 최근에 들어온 경우
4. search: 위 조건이 모두 아니면 천천히 직진
"""

import math
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64, String
from vision_msgs.msg import Detection2DArray


class NavigationNode(Node):
    """카메라와 LiDAR 입력으로 키와 쓰로틀 명령을 발행합니다."""

    def __init__(self):
        """파라미터, Publisher, Subscriber, 타이머를 초기화합니다."""
        super().__init__(
            "navigation_node",
            automatically_declare_parameters_from_overrides=True,
        )

        # 파라미터 가져오기
        self.scan_topic = (
            self.get_parameter_or(
                "scan_topic",
                Parameter("scan_topic", Parameter.Type.STRING, "/scan"),
            )
            .get_parameter_value()
            .string_value
        )
        self.detections_topic = (
            self.get_parameter_or(
                "detections_topic",
                Parameter(
                    "detections_topic",
                    Parameter.Type.STRING,
                    "/detections",
                ),
            )
            .get_parameter_value()
            .string_value
        )
        self.throttle_topic = (
            self.get_parameter_or(
                "throttle_topic",
                Parameter(
                    "throttle_topic",
                    Parameter.Type.STRING,
                    "actuator/thruster/percentage",
                ),
            )
            .get_parameter_value()
            .string_value
        )
        self.key_degree_topic = (
            self.get_parameter_or(
                "key_degree_topic",
                Parameter(
                    "key_degree_topic",
                    Parameter.Type.STRING,
                    "actuator/key/degree",
                ),
            )
            .get_parameter_value()
            .string_value
        )
        self.status_topic = (
            self.get_parameter_or(
                "status_topic",
                Parameter(
                    "status_topic",
                    Parameter.Type.STRING,
                    "navigation/status",
                ),
            )
            .get_parameter_value()
            .string_value
        )
        self.tick_hz = (
            self.get_parameter_or(
                "tick_hz",
                Parameter("tick_hz", Parameter.Type.DOUBLE, 10.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.image_width = (
            self.get_parameter_or(
                "image_width",
                Parameter("image_width", Parameter.Type.DOUBLE, 640.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.target_label = (
            self.get_parameter_or(
                "target_label",
                Parameter("target_label", Parameter.Type.STRING, "person"),
            )
            .get_parameter_value()
            .string_value
        )
        self.detection_timeout_sec = (
            self.get_parameter_or(
                "detection_timeout_sec",
                Parameter("detection_timeout_sec", Parameter.Type.DOUBLE, 0.7),
            )
            .get_parameter_value()
            .double_value
        )
        self.scan_timeout_sec = (
            self.get_parameter_or(
                "scan_timeout_sec",
                Parameter("scan_timeout_sec", Parameter.Type.DOUBLE, 1.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.front_sector_deg = (
            self.get_parameter_or(
                "front_sector_deg",
                Parameter("front_sector_deg", Parameter.Type.DOUBLE, 35.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.obstacle_distance = (
            self.get_parameter_or(
                "obstacle_distance",
                Parameter("obstacle_distance", Parameter.Type.DOUBLE, 1.2),
            )
            .get_parameter_value()
            .double_value
        )
        self.stop_distance = (
            self.get_parameter_or(
                "stop_distance",
                Parameter("stop_distance", Parameter.Type.DOUBLE, 0.5),
            )
            .get_parameter_value()
            .double_value
        )
        self.stop_throttle = (
            self.get_parameter_or(
                "stop_throttle",
                Parameter("stop_throttle", Parameter.Type.DOUBLE, 0.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.track_throttle = (
            self.get_parameter_or(
                "track_throttle",
                Parameter("track_throttle", Parameter.Type.DOUBLE, 18.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.avoid_throttle = (
            self.get_parameter_or(
                "avoid_throttle",
                Parameter("avoid_throttle", Parameter.Type.DOUBLE, 14.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.search_throttle = (
            self.get_parameter_or(
                "search_throttle",
                Parameter("search_throttle", Parameter.Type.DOUBLE, 10.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.center_key_degree = (
            self.get_parameter_or(
                "center_key_degree",
                Parameter("center_key_degree", Parameter.Type.DOUBLE, 90.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.min_key_degree = (
            self.get_parameter_or(
                "min_key_degree",
                Parameter("min_key_degree", Parameter.Type.DOUBLE, 60.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.max_key_degree = (
            self.get_parameter_or(
                "max_key_degree",
                Parameter("max_key_degree", Parameter.Type.DOUBLE, 120.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.track_key_delta = (
            self.get_parameter_or(
                "track_key_delta",
                Parameter("track_key_delta", Parameter.Type.DOUBLE, 25.0),
            )
            .get_parameter_value()
            .double_value
        )
        self.avoid_key_delta = (
            self.get_parameter_or(
                "avoid_key_delta",
                Parameter("avoid_key_delta", Parameter.Type.DOUBLE, 24.0),
            )
            .get_parameter_value()
            .double_value
        )

        self.last_scan: Optional[LaserScan] = None
        self.last_scan_time = None
        self.last_detection = None
        self.last_detection_time = None
        self.last_mode = ""

        self.create_subscription(
            LaserScan,
            self.scan_topic,
            self.scan_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Detection2DArray,
            self.detections_topic,
            self.detections_callback,
            qos_profile_sensor_data,
        )

        self.throttle_pub = self.create_publisher(
            Float64,
            self.throttle_topic,
            10,
        )
        self.key_degree_pub = self.create_publisher(
            Float64,
            self.key_degree_topic,
            10,
        )
        self.status_pub = self.create_publisher(String, self.status_topic, 10)

        self.create_timer(1.0 / self.tick_hz, self.timer_callback)
        self.get_logger().info("navigation node started")

    def scan_callback(self, msg: LaserScan):
        """가장 최근 LiDAR scan 데이터를 저장합니다."""
        self.last_scan = msg
        self.last_scan_time = self.get_clock().now()

    def detections_callback(self, msg: Detection2DArray):
        """파라미터로 지정한 label의 YOLO detection을 저장합니다."""
        self.last_detection = None
        for detection in msg.detections:
            if detection.id == self.target_label:
                self.last_detection = {
                    "label": detection.id,
                    "center_x": detection.bbox.center.position.x,
                }
                self.last_detection_time = self.get_clock().now()
                return

    def timer_callback(self):
        """현재 센서 상태에 맞는 주행 모드를 하나 선택하고 명령을 발행합니다."""
        if self.is_stop_needed():
            self.publish_command(
                self.stop_throttle,
                self.center_key_degree,
                "stop",
            )
            return
        if self.is_obstacle_ahead():
            key_degree = self.get_avoid_key_degree()
            self.publish_command(self.avoid_throttle, key_degree, "avoid")
            return
        if self.is_target_visible():
            key_degree = self.get_track_key_degree()
            self.publish_command(self.track_throttle, key_degree, "track")
            return
        self.publish_command(
            self.search_throttle,
            self.center_key_degree,
            "search",
        )

    def is_stop_needed(self):
        """장애물이 너무 가깝거나 scan이 오래되면 True를 반환합니다."""
        front_min = self.range_min(
            -self.front_sector_deg,
            self.front_sector_deg,
        )
        if front_min is not None and front_min < self.stop_distance:
            return True
        return not self.is_scan_fresh()

    def is_obstacle_ahead(self):
        """전방 장애물이 회피 거리 안에 있으면 True를 반환합니다."""
        front_min = self.range_min(
            -self.front_sector_deg,
            self.front_sector_deg,
        )
        return front_min is not None and front_min < self.obstacle_distance

    def is_scan_fresh(self):
        """최근 LiDAR 데이터가 있으면 True를 반환합니다."""
        if self.last_scan_time is None:
            return False
        age = (self.get_clock().now() - self.last_scan_time).nanoseconds / 1e9
        return age <= self.scan_timeout_sec

    def is_target_visible(self):
        """최근 타겟 detection이 있으면 True를 반환합니다."""
        if self.last_detection is None or self.last_detection_time is None:
            return False
        age = (self.get_clock().now() - self.last_detection_time).nanoseconds / 1e9
        return age <= self.detection_timeout_sec

    def get_track_key_degree(self):
        """타겟의 화면 가로 오차를 키 각도로 변환합니다."""
        image_center_x = self.image_width / 2.0
        error = (self.last_detection["center_x"] - image_center_x) / image_center_x
        key_degree = self.center_key_degree + (error * self.track_key_delta)
        return self.clamp_key_degree(key_degree)

    def get_avoid_key_degree(self):
        """가장 가까운 전방 장애물의 반대 방향으로 회피 키 각도를 계산합니다."""
        obstacle_angle = self.closest_obstacle_angle(
            -self.front_sector_deg,
            self.front_sector_deg,
        )

        if obstacle_angle is not None and obstacle_angle > 0.0:
            key_degree = self.center_key_degree + self.avoid_key_delta
        elif obstacle_angle is not None and obstacle_angle < 0.0:
            key_degree = self.center_key_degree - self.avoid_key_delta
        else:
            key_degree = self.center_key_degree + self.avoid_key_delta
        return self.clamp_key_degree(key_degree)

    def range_min(self, min_deg, max_deg):
        """지정한 각도 범위 안에서 유효한 LiDAR 거리 최솟값을 반환합니다."""
        if self.last_scan is None:
            return None

        min_rad = math.radians(min_deg)
        max_rad = math.radians(max_deg)
        ranges = []

        for index, distance in enumerate(self.last_scan.ranges):
            if not math.isfinite(distance):
                continue
            if distance < self.last_scan.range_min:
                continue
            if distance > self.last_scan.range_max:
                continue

            angle = self.last_scan.angle_min + index * self.last_scan.angle_increment
            if min_rad <= angle <= max_rad:
                ranges.append(distance)

        return min(ranges) if ranges else None

    def closest_obstacle_angle(self, min_deg, max_deg):
        """지정한 각도 범위 안에서 가장 가까운 장애물의 각도를 반환합니다."""
        if self.last_scan is None:
            return None

        min_rad = math.radians(min_deg)
        max_rad = math.radians(max_deg)
        closest_distance = None
        closest_angle = None

        for index, distance in enumerate(self.last_scan.ranges):
            if not math.isfinite(distance):
                continue
            if distance < self.last_scan.range_min:
                continue
            if distance > self.last_scan.range_max:
                continue

            angle = self.last_scan.angle_min + index * self.last_scan.angle_increment
            if min_rad <= angle <= max_rad:
                if closest_distance is None or distance < closest_distance:
                    closest_distance = distance
                    closest_angle = angle

        return closest_angle

    def publish_command(self, throttle, key_degree, mode):
        """쓰로틀, 키 각도(degree), 현재 주행 모드를 발행합니다."""
        key_degree = self.clamp_key_degree(key_degree)

        throttle_msg = Float64()
        throttle_msg.data = float(throttle)
        self.throttle_pub.publish(throttle_msg)

        key_degree_msg = Float64()
        key_degree_msg.data = float(key_degree)
        self.key_degree_pub.publish(key_degree_msg)

        status_msg = String()
        status_msg.data = mode
        self.status_pub.publish(status_msg)

        if mode != self.last_mode:
            self.get_logger().info(f"mode: {mode}")
            self.last_mode = mode

    def clamp_key_degree(self, value):
        """키 각도를 설정된 서보 범위 안으로 제한합니다."""
        return max(self.min_key_degree, min(self.max_key_degree, value))


def main(args=None):
    """Navigation 노드를 실행합니다."""
    rclpy.init(args=args)
    node = NavigationNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard Interrupt")
    finally:
        # 노드 종료 시 선박이 계속 움직이지 않도록 정지 명령을 보냅니다.
        node.publish_command(
            node.stop_throttle,
            node.center_key_degree,
            "shutdown",
        )
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
