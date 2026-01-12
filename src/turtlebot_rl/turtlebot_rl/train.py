import rclpy
from turtlebot_rl.env.turtlebot_env import TurtleBotEnv
from stable_baselines3 import PPO

def main():
    # Initialize ROS 2
    rclpy.init()
    
    # Create Environment
    env = TurtleBotEnv()
    
    # Create Model (PPO Agent)
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003, device="cuda")
    
    print("Starting Curriculum Training...")
    try:
        # Train for 50,000 steps
        model.learn(total_timesteps=50000)
        
        # Save the result
        model.save("turtlebot_curriculum_model")
        print("Model Saved!")
        
    except KeyboardInterrupt:
        print("Training stopped manually.")
        model.save("turtlebot_curriculum_model_interrupted")

    env.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()