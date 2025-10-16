import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
num_stars = 50
time_steps = 100
dt = 0.01  # Time step
G = 1.0  # Gravitational constant

# Initialize star positions and velocities
np.random.seed(42)  # for reproducibility
positions = np.random.rand(num_stars, 2) * 10  # Positions in 2D space
velocities = np.random.rand(num_stars, 2) - 0.5  # Initial velocities
masses = np.random.rand(num_stars) + 0.5 # masses between 0.5 and 1.5

# Function to calculate gravitational forces
def calculate_forces(positions, masses, G):
    num_stars = positions.shape[0]
    forces = np.zeros_like(positions)
    for i in range(num_stars):
        for j in range(num_stars):
            if i != j:
                r = positions[j] - positions[i]
                dist = np.linalg.norm(r)
                force_magnitude = G * masses[i] * masses[j] / (dist**2 + 0.01) # softening parameter to avoid infinities
                force_direction = r / dist
                forces[i] += force_magnitude * force_direction
    return forces

# Simulation loop
history = []
for t in range(time_steps):
    forces = calculate_forces(positions, masses, G)
    accelerations = forces / masses[:, np.newaxis]
    velocities += accelerations * dt
    positions += velocities * dt
    history.append(positions.copy()) # Store positions at each timestep

# Visualization
history = np.array(history)

# Create animation (or static plot of final state)
fig, ax = plt.subplots()
ax.set_xlim(np.min(positions[:,0])-1, np.max(positions[:,0])+1)
ax.set_ylim(np.min(positions[:,1])-1, np.max(positions[:,1])+1)
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_title("Star Cluster Simulation")

for i in range(num_stars):
    ax.plot(history[:, i, 0], history[:, i, 1], alpha=0.5)  # Plot trajectory

ax.scatter(positions[:, 0], positions[:, 1], s=masses*20, c='red', label='Final Positions') # plot final positions
ax.legend()

plt.show()