import gymnasium as gym
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Empty
from rclpy.qos import QoSProfile
from collections import deque

class TurtleBotEnv(gym.Env, Node):
    def __init__(self):
        gym.Env.__init__(self)
        Node.__init__(self, 'turtlebot_env_node')

        # --- HOMEWORK METRICS ---
        self.success_history = deque(maxlen=20)
        self.curriculum_level = 0 
        
        # --- CONFIGURATION ---
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.max_steps = 400
        self.current_step = 0
        self.prev_distance = 0.0
        self.prev_action_angular = 0.0
        
        # --- ROS 2 INTERFACE ---
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, QoSProfile(depth=10))
        self.reset_client = self.create_client(Empty, '/reset_simulation')

        # --- BUFFERS ---
        self.scan_data = np.ones(360) * 10.0
        self.position = {'x': 0.0, 'y': 0.0}

        # --- GYM SPACES ---
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, -1.0]), high=np.array([0.22, 1.0]), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=0.0, high=30.0, shape=(362,), dtype=np.float32
        )

    def odom_callback(self, msg):
        self.position['x'] = msg.pose.pose.position.x
        self.position['y'] = msg.pose.pose.position.y

    def scan_callback(self, msg):
        self.scan_data = np.array(msg.ranges)
        self.scan_data = np.nan_to_num(self.scan_data, posinf=3.5, nan=3.5)

    def step(self, action):
        # 1. EXECUTE ACTION
        cmd = Twist()
        cmd.linear.x = float(action[0])
        cmd.angular.z = float(action[1])
        self.cmd_vel_pub.publish(cmd)
        
        rclpy.spin_once(self, timeout_sec=0.05)
        self.current_step += 1

        # 2. CALCULATE STATE
        dist_to_goal = np.sqrt((self.goal_x - self.position['x'])**2 + 
                               (self.goal_y - self.position['y'])**2)
        angle_to_goal = np.arctan2(self.goal_y - self.position['y'], 
                                   self.goal_x - self.position['x'])
        state = np.concatenate((self.scan_data, [dist_to_goal, angle_to_goal])).astype(np.float32)

        # 3. FACTORIZED REWARD
        reward = 0.0
        done = False
        info = {}

        # A. Progress Reward (Lures robot to the green hexagon)
        progress = self.prev_distance - dist_to_goal
        reward += progress * 10.0
        self.prev_distance = dist_to_goal
        
        # B. Collision Penalty (Avoids white poles)
        min_laser = np.min(self.scan_data)
        if min_laser < 0.20:
            done = True
            reward -= 20.0 # Crash penalty
            self.success_history.append(0)
            info['result'] = 'crash'
        elif min_laser < 0.5:
            reward -= 2.0 * (0.5 - min_laser) # Safety buffer

        # C. Smooth Steering
        reward -= 0.5 * abs(action[1] - self.prev_action_angular)
        self.prev_action_angular = action[1]

        # D. Success (Reached the "Opposite End")
        if dist_to_goal < 0.30:
            done = True
            reward += 50.0 # Big Success Reward
            self.success_history.append(1)
            info['result'] = 'success'
            print(f"Goal Reached! Level: {self.curriculum_level}")

        # Timeout
        if self.current_step >= self.max_steps:
            done = True
            self.success_history.append(0)
            info['result'] = 'timeout'
        
        return state, reward, done, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 1. Reset Gazebo
        while not self.reset_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('waiting for reset service...')
        req = Empty.Request()
        future = self.reset_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        # 2. CURRICULUM LOGIC (Based on success rate)
        if len(self.success_history) > 0:
            success_rate = sum(self.success_history) / len(self.success_history)
        else:
            success_rate = 0.0

        if len(self.success_history) >= 10 and success_rate > 0.8:
            self.curriculum_level = min(self.curriculum_level + 1, 2) # Max level 2
            self.success_history.clear()
            print(f"PROMOTED to Level {self.curriculum_level}!")

        # 3. SET GOAL (Targeting the Green Hexagon)
        # We assume the robot spawns roughly at (0,0) or (-2, 0).
        # We set the goal strictly along the X-axis towards the opposite wall.
        
        if self.curriculum_level == 0:
            # Level 0: Short hop (Before the white poles)
            target_distance = 0.5 
        elif self.curriculum_level == 1:
            # Level 1: Through the poles
            target_distance = 1.5
        else:
            # Level 2: The Green Hexagon (Opposite Wall)
            target_distance = 2.5 

        # NOTE: Adjust 'target_angle' if your robot faces the wrong way. 
        # 0.0 usually means "Straight Ahead" in the world frame.
        target_angle = 0.0 
        
        self.goal_x = target_distance * np.cos(target_angle)
        self.goal_y = target_distance * np.sin(target_angle)
        
        # Reset state variables
        self.current_step = 0
        self.prev_distance = np.sqrt((self.goal_x)**2 + (self.goal_y)**2) # Approx distance
        self.prev_action_angular = 0.0
        
        # Get observation
        rclpy.spin_once(self, timeout_sec=0.2)
        state = np.concatenate((self.scan_data, [self.prev_distance, 0.0])).astype(np.float32)
        
        return state, {}