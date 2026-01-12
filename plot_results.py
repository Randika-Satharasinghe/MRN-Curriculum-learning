import matplotlib.pyplot as plt

# Data from your training logs (Step 0 to 51,200)
timesteps = [
    2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 
    18432, 20480, 22528, 24576, 26624, 28672, 30720, 32768, 
    34816, 36864, 38912, 40960, 43008, 45056, 47104, 49152, 51200
]

rewards = [
    -34.7, -34.1, -33.6, -31.3, -34.2, -32.1, -40.8, -44.6, 
    -51.6, -59.1, -44.8, -50.6, -56.4, -62.1, -67.9, -73.3, 
    -79.1, -46.6, -51.9, -56.5, -61.4, -66.1, -70.9, -76.3, -44.9
]

# Create the graph
plt.figure(figsize=(10, 6))
plt.plot(timesteps, rewards, marker='o', linestyle='-', color='#007acc', label='Avg Reward')

# Styling to make it look professional for homework
plt.title('Training Progress: Average Episodic Reward', fontsize=14)
plt.xlabel('Total Timesteps', fontsize=12)
plt.ylabel('Average Reward', fontsize=12)
plt.axhline(y=-30, color='r', linestyle='--', label='Goal Threshold') # Optional reference line
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# Save the image
plt.savefig('training_graph.png')
print("Success! Graph saved as 'training_graph.png'")
