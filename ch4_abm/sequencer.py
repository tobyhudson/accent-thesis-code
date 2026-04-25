"""
Sequencer for running the accentual retraction ABM and generating visualizations.

Runs the ImitationGame model for a specified number of steps, logs the population-
level mean lexicon at each step, and produces plots showing syllable duration
trajectories over time.
"""

import numpy as np
import matplotlib.pyplot as plt
from model import ImitationGame


def run_simulation(n_agents=50, n_steps=5000, save_plot=True):
    """
    Run the ABM simulation and plot results.
    
    Args:
        n_agents: Number of speaker agents
        n_steps: Number of simulation steps
        save_plot: Whether to save the output figure
        
    Returns:
        means_over_time: Array of shape (n_steps, 3) containing mean syllable
                        durations at each timestep
    """
    # Initialize model
    model = ImitationGame(n_agents=n_agents)
    
    # Storage for population means at each step
    means_over_time = []
    
    # Run simulation
    for step in range(n_steps):
        model.step()
        
        # Collect all agents' current lexicon means
        all_lexicons = []
        for agent in model.schedule.agents:
            all_lexicons.append(np.mean(agent.lexicon, axis=0))
        
        # Store population mean
        population_mean = np.mean(all_lexicons, axis=0)
        means_over_time.append(population_mean)
        
        # Progress indicator
        if (step + 1) % 500 == 0:
            print(f"Step {step + 1}/{n_steps}")
    
    means_over_time = np.array(means_over_time)
    
    # Plot results
    fig, ax = plt.subplots(figsize=(10, 6))
    
    steps = np.arange(n_steps)
    ax.plot(steps, means_over_time[:, 0], 'k-', label='Syllable 1', linewidth=2)
    ax.plot(steps, means_over_time[:, 1], 'r-', label='Syllable 2', linewidth=2)
    ax.plot(steps, means_over_time[:, 2], 'b-', label='Syllable 3', linewidth=2)
    
    ax.set_xlabel('Simulation step', fontsize=12)
    ax.set_ylabel('Mean duration (population average)', fontsize=12)
    ax.set_title(f'Accentual retraction via phonetic drift (n={n_agents} agents)', 
                 fontsize=14)
    ax.legend(frameon=False, fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_plot:
        plt.savefig('abm_retraction_output.png', dpi=300, bbox_inches='tight')
        print("Plot saved: abm_retraction_output.png")
    
    plt.show()
    
    return means_over_time


if __name__ == "__main__":
    print("Running accentual retraction simulation...")
    results = run_simulation(n_agents=50, n_steps=5000, save_plot=True)
    print("Simulation complete.")
