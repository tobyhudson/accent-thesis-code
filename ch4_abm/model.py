"""
Agent-based model of accentual retraction via phonetic drift and perceptual learning.

Implements the de Saussure-Pedersen retraction phenomenon: a multi-agent simulation
where stress gradually shifts from penult to antepenult through cumulative phonetic
drift and perception-update cycles.

Based on: Schelling-style segregation dynamics applied to phonological change.
"""

from mesa import Agent, Model
from mesa.time import RandomActivation
import random
import numpy as np
from scipy.stats import norm
from scipy import spatial


class Speaker(Agent):
    """
    Individual speaker agent with a two-entry mental lexicon.
    
    Each entry represents a syllable duration pattern. Agents produce forms
    with added noise and update their lexicon based on perceived input.
    """

    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        # Initialize with conservative pattern: stress on syllable 2
        # Format: [syl1_duration, syl2_duration, syl3_duration]
        self.lexicon = np.array([[0.3, 0.2, 0.2], [0.2, 0.3, 0.2]])
        self.global_array = []

    def noise_generator(self):
        """
        Generate Brownian noise to add to articulation.
        
        Returns small random perturbations (±1% to ±5%) to each syllable duration.
        """
        sinearray = np.random.choice([-1, 1], size=3)
        noisearray = np.random.uniform(low=0.01, high=0.05, size=3)
        noisearray = np.multiply(noisearray, sinearray)
        return noisearray

    def perceptor(self, articulation):
        """
        Perceive incoming articulation and update mental lexicon.
        
        Args:
            articulation: 3-element array of syllable durations from speaker
            
        Updates the lexicon entry most similar to the perceived (noisy) input
        by averaging it with the input.
        """
        noisy_articulation = articulation + self.noise_generator()
        similarities = []
        for i in range(self.lexicon.shape[0]):
            similarities.append(
                1 - spatial.distance.cosine(noisy_articulation, self.lexicon[i])
            )
        similarities = np.array(similarities)
        max_similarity_index = np.argmax(similarities)
        self.lexicon[max_similarity_index] = np.mean(
            [self.lexicon[max_similarity_index], noisy_articulation], axis=0
        )

    def step(self):
        """
        One interaction step: produce form and transmit to random listener.
        
        Randomly selects one lexicon entry, produces it (the conservative
        penult-stress form), and sends to a random other agent who updates
        their lexicon accordingly.
        """
        selector = np.random.choice([0, 1])
        self.active = self.lexicon[selector]
        listeners_list = [i for i in range(len(self.model.schedule.agents))]
        listeners_list.remove(self.unique_id)
        listener_id = np.random.choice(listeners_list)
        self.model.schedule.agents[listener_id].perceptor(self.active)
        self.global_array.append(np.mean(self.lexicon, axis=0))


class ImitationGame(Model):
    """
    Multi-agent model of phonetic drift leading to stress retraction.
    
    A population of Speaker agents interact randomly. Each produces the
    conservative form (second-syllable stress) with added noise; listeners
    match incoming signals to their mental lexicons and update accordingly.
    Over time, cumulative drift can cause the stress peak to shift leftward.
    """

    def __init__(self, n_agents=50):
        """
        Initialize the simulation.
        
        Args:
            n_agents: Number of speaker agents in the population
        """
        self.num_agents = n_agents
        self.schedule = RandomActivation(self)
        
        # Create agents
        for i in range(self.num_agents):
            a = Speaker(i, self)
            self.schedule.add(a)

    def step(self):
        """Advance model by one step: all agents interact once."""
        self.schedule.step()
