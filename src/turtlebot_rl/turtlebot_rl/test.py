import rclpy
from turtlebot_rl.env.turtlebot_env import TurtleBotEnv
from stable_baselines3 import PPO
import time

def main():
    rclpy.init()
    
    # 1. Setup the Environment
    env = TurtleBotEnv()
    
    # 2. Load the Trained Model
    # Make sure this filename matches exactly what you saved!
    model_path = "turtlebot_curriculum_model" 
    
    try:
        model = PPO.load(model_path)
        print("Model loaded successfully!")
    except FileNotFoundError:
        print(f"Error: Could not find {model_path}.zip. Did you name it differently?")
        return

    # 3. Run the Test Loop
    obs, _ = env.reset()
    
    print("---------------------------------------")
    print("STARTING TEST RUN (Press Ctrl+C to stop)")
    print("---------------------------------------")
    
    try:
        while True:
            # predictable=True turns off random exploration (Deterministic Mode)
            action, _ = model.predict(obs, deterministic=True)
            
            obs, reward, done, truncated, info = env.step(action)
            
            if done:
                result = info.get('result', 'unknown')
                print(f"Episode Finished. Result: {result}")
                obs, _ = env.reset()
                time.sleep(1.0) # Pause briefly between runs
                
    except KeyboardInterrupt:
        print("Test stopped.")
    
    env.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()