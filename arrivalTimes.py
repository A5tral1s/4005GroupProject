import numpy as np
import math

def generate_commute_times(seed):
    # Parameters
    lam = 40.0  # Mean rate (40 events per unit time, e.g., per hour)
    T = 1.0     # Total time duration (e.g., 1 hour)
    # Optional: set seed for reproducibility
    rng = np.random.default_rng(seed=seed)

    # Generate inter-arrival times until total time exceeds T
    inter_arrival_times = []
    current_time = 0.0

    while current_time < T:
        # Draw next inter-arrival time from Exponential(scale = 1/lam)
        dt = rng.exponential(scale=1.0 / lam)
        current_time += dt
        if current_time < T:
            inter_arrival_times.append(dt)

    # Cumulative sum gives the exact timestamps of each event
    arrival_times = np.cumsum(inter_arrival_times)

    print(f"Total events occurred: {len(arrival_times)}")
    print(f"First 5 arrival times: {arrival_times[:5].round(4)}")
    print(f"all arrival times: {arrival_times.round(4)}")


if __name__ == "__main__":
  # This only runs if you execute helper.py directly
  generate_commute_times(32)

def generate_provincial_times(coach, business, seed):
    mean = 75
    std_dev = math.sqrt(50)
    rng = np.random.default_rng(seed=seed)
    samples1 = rng.normal(loc=mean, scale=std_dev, size=coach)
    samples2 = rng.normal(loc=mean, scale=std_dev, size=business)

    return samples1, samples2

def generate_commuter_seats(seed):
    # Parameters
    num_seats = 40  # Total number of seats
    seat_status = ["Filled", "Empty"]
    probabilities = [0.85, 0.15]  # Probability of being filled vs empty

    # Optional: set seed for reproducibility
    rng = np.random.default_rng(seed=seed)

    # Generate seat occupancy
    seats = rng.choice(seat_status, size=num_seats, p=probabilities)

    print(f"Total seats: {num_seats}")
    print(f"First 10 seat statuses: {seats[:10]}")
    return seats

def generate_provincial_seats(seed):
    # Parameters
    seat = ["Filled", "Empty"]
    businessProb = [0.75, 0.25]
    coachProb = [0.85, 0.15]

    # Optional: set seed for reproducibility
    rng = np.random.default_rng(seed=seed)

    # Generate seat occupancy
    business = rng.choice(seat, size=40, p=businessProb)
    coach = rng.choice(seat, size=140, p=coachProb)

    return business, coach

def generate_seed_values(starter, amount):
    rng = np.random.default_rng(seed=starter)
    values = rng.integers(1, 200, size=amount)
    return values
