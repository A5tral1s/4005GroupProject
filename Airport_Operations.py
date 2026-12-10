"""
Airport_Operations.py
Regional airport discrete-event simulation for SYSC 4005.

This file is self-contained. It does not modify or depend on arrivalTimes.py
or PassengerSeats.py.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import random
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class Config:
    """All changeable model inputs; times are measured in minutes."""

    horizon_days: int = 7

    # Passenger demand and flight capacities
    commuter_arrival_rate_per_hour: float = 40.0
    commuter_capacity: int = 40
    provincial_coach_capacity: int = 140
    provincial_business_capacity: int = 40
    provincial_coach_occupancy: float = 0.85
    provincial_business_occupancy: float = 0.75

    # Ticket prices and flight operating costs ($)
    commuter_ticket: float = 200.0
    provincial_coach_ticket: float = 500.0
    provincial_business_ticket: float = 1000.0
    commuter_flight_cost: float = 1500.0
    provincial_flight_cost: float = 12000.0

    # Check-in staffing and service
    business_checkin_servers: int = 1
    coach_checkin_servers: int = 3
    checkin_agent_wage_per_hour: float = 35.0
    boarding_pass_mean: float = 2.0
    bag_processing_mean_per_bag: float = 1.0
    other_delay_mean: float = 3.0

    # Security
    business_security_servers: int = 1
    coach_security_servers: int = 2
    security_mean: float = 3.0

    # Provincial arrival lead-time distribution
    provincial_lead_mean: float = 75.0
    provincial_lead_variance: float = 50.0
    provincial_lead_min: float = 0.0
    provincial_lead_max: float = 180.0

    @property
    def horizon(self) -> float:
        return self.horizon_days * 24.0 * 60.0

    def validate(self) -> None:
        if self.horizon_days <= 0:
            raise ValueError("horizon_days must be positive.")
        if self.commuter_arrival_rate_per_hour < 0:
            raise ValueError("Commuter arrival rate cannot be negative.")
        if not 0 <= self.provincial_coach_occupancy <= 1:
            raise ValueError("Coach occupancy must be between 0 and 1.")
        if not 0 <= self.provincial_business_occupancy <= 1:
            raise ValueError("Business occupancy must be between 0 and 1.")
        for name in (
            "business_checkin_servers", "coach_checkin_servers",
            "business_security_servers", "coach_security_servers",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.provincial_lead_variance < 0:
            raise ValueError("Provincial lead-time variance cannot be negative.")
        if self.provincial_lead_min < 0:
            raise ValueError("Provincial lead-time minimum cannot be negative.")
        if self.provincial_lead_max <= self.provincial_lead_min:
            raise ValueError("Provincial lead-time maximum must exceed minimum.")


@dataclass
class Passenger:
    passenger_id: int
    passenger_type: str             # "commuter" or "provincial"
    cabin: str                      # "coach" or "business"
    arrival_time: float
    ticket_price: float
    flight_departure: Optional[float] = None
    bags: int = 0
    checkin_queue_enter: Optional[float] = None
    security_queue_enter: Optional[float] = None
    checkin_start: Optional[float] = None
    checkin_end: Optional[float] = None
    security_start: Optional[float] = None
    security_end: Optional[float] = None
    checkin_wait: float = 0.0
    security_wait: float = 0.0
    gate_wait: float = 0.0
    refund: float = 0.0
    outcome: str = "in_system"


@dataclass
class Flight:
    flight_type: str
    departure_time: float
    capacity: int
    passengers: List[Passenger] = field(default_factory=list)
    boarded: int = 0


class QueueStats:
    """Time-weighted queue-length statistics."""

    def __init__(self) -> None:
        self.last_change = 0.0
        self.area = 0.0
        self.current_length = 0
        self.maximum = 0

    def change(self, new_length: int, now: float) -> None:
        self.area += self.current_length * max(0.0, now - self.last_change)
        self.last_change = now
        self.current_length = new_length
        self.maximum = max(self.maximum, new_length)

    def mean_length(self, horizon: float) -> float:
        if horizon <= 0:
            return 0.0
        area = self.area + self.current_length * max(0.0, horizon - self.last_change)
        return area / horizon


class ResourcePool:
    """A FIFO queue and a fixed number of identical servers."""

    def __init__(self, name: str, server_count: int) -> None:
        if server_count < 1:
            raise ValueError("A resource pool must have at least one server.")
        self.name = name
        self.server_count = server_count
        self.available_servers = server_count
        self.queue: Deque[Tuple[Passenger, float]] = deque()
        self.queue_stats = QueueStats()
        self.busy_time = 0.0

    def enqueue(self, passenger: Passenger, now: float) -> None:
        self.queue.append((passenger, now))
        self.queue_stats.change(len(self.queue), now)

    def dequeue(self, now: float) -> Optional[Passenger]:
        if not self.queue:
            return None
        passenger, entered = self.queue.popleft()
        self.queue_stats.change(len(self.queue), now)
        # The relevant station records the wait when service begins.
        return passenger


def exponential(rng: random.Random, mean: float) -> float:
    if mean <= 0:
        return 0.0
    return rng.expovariate(1.0 / mean)


def generate_truncated_normal(
    rng: random.Random, mean: float, variance: float,
    lower: float, upper: float
) -> float:
    """Generate a normal variate by rejection sampling within [lower, upper]."""
    if variance == 0:
        return min(upper, max(lower, mean))
    sd = math.sqrt(variance)
    for _ in range(10000):
        value = rng.gauss(mean, sd)
        if lower <= value <= upper:
            return value
    # Extremely unlikely fallback; keeps the variate physically meaningful.
    return min(upper, max(lower, rng.gauss(mean, sd)))


def generate_bags(rng: random.Random, passenger_type: str) -> int:
    u = rng.random()
    if passenger_type == "commuter":
        if u < 0.70:
            return 0
        if u < 0.95:
            return 1
        return 2
    if u < 0.30:
        return 0
    if u < 0.80:
        return 1
    return 2


class AirportSimulation:
    """
    Discrete-event airport model.

    Equal-time event priorities:
      0 = service completion
      1 = passenger arrival
      2 = flight departure

    This means a passenger completing security exactly at departure time
    catches the provincial flight, as required by the project description.
    """

    def __init__(
        self, config: Optional[Config] = None,
        seed: int = 1000, trace: bool = False
    ) -> None:
        self.cfg = config or Config()
        self.cfg.validate()
        self.rng = random.Random(seed)
        self.seed = seed
        self.trace = trace
        self.now = 0.0
        self.event_counter = 0
        self.events: List[Tuple[float, int, int, str, object]] = []

        self.next_passenger_id = 1
        self.passengers: List[Passenger] = []
        self.flights: List[Flight] = []
        self.commuter_gate: Deque[Passenger] = deque()

        self.business_checkin = ResourcePool(
            "business_checkin", self.cfg.business_checkin_servers)
        self.coach_checkin = ResourcePool(
            "coach_checkin", self.cfg.coach_checkin_servers)
        self.business_security = ResourcePool(
            "business_security", self.cfg.business_security_servers)
        self.coach_security = ResourcePool(
            "coach_security", self.cfg.coach_security_servers)

        self.checkin_waits: List[float] = []
        self.security_waits: List[float] = []
        self.gate_waits: List[float] = []

        self.provincial_total = 0
        self.provincial_boarded = 0
        self.provincial_missed = 0
        self.commuter_total = 0
        self.commuter_boarded = 0
        self.commuter_left_behind_at_horizon = 0

        self.ticket_revenue = 0.0
        self.refunds = 0.0
        self.flight_operating_cost = 0.0
        self.staffing_cost = 0.0

        self._create_flights_and_arrivals()

    def schedule(self, time: float, priority: int,
                 event_type: str, payload: object) -> None:
        if time < -1e-9:
            raise ValueError("Events before simulation start are not allowed.")
        if time <= self.cfg.horizon + 1e-9:
            self.event_counter += 1
            heapq.heappush(
                self.events,
                (time, priority, self.event_counter, event_type, payload)
            )

    def log(self, message: str) -> None:
        if self.trace:
            print(f"[{self.now:9.2f} min] {message}")

    def _new_passenger(
        self, passenger_type: str, cabin: str, arrival: float,
        price: float, flight_departure: Optional[float] = None
    ) -> Passenger:
        p = Passenger(
            self.next_passenger_id, passenger_type, cabin,
            arrival, price, flight_departure
        )
        self.next_passenger_id += 1
        p.bags = generate_bags(self.rng, passenger_type)
        self.passengers.append(p)
        return p

    def _create_flights_and_arrivals(self) -> None:
        horizon = self.cfg.horizon

        # Commuter flights depart every hour on the half-hour.
        departure = 30.0
        while departure <= horizon + 1e-9:
            flight = Flight("commuter", departure, self.cfg.commuter_capacity)
            self.flights.append(flight)
            self.schedule(departure, 2, "commuter_departure", flight)
            departure += 60.0

        # Provincial flights depart every six hours. The first departure
        # after the empty-system start is at 06:00 (minute 360).
        departure = 360.0
        while departure <= horizon + 1e-9:
            flight = Flight(
                "provincial", departure,
                self.cfg.provincial_coach_capacity
                + self.cfg.provincial_business_capacity
            )
            self.flights.append(flight)
            self.schedule(departure, 2, "provincial_departure", flight)

            business_count = sum(
                self.rng.random() < self.cfg.provincial_business_occupancy
                for _ in range(self.cfg.provincial_business_capacity)
            )
            coach_count = sum(
                self.rng.random() < self.cfg.provincial_coach_occupancy
                for _ in range(self.cfg.provincial_coach_capacity)
            )

            for cabin, count, price in (
                ("business", business_count, self.cfg.provincial_business_ticket),
                ("coach", coach_count, self.cfg.provincial_coach_ticket),
            ):
                for _ in range(count):
                    lead = generate_truncated_normal(
                        self.rng, self.cfg.provincial_lead_mean,
                        self.cfg.provincial_lead_variance,
                        self.cfg.provincial_lead_min,
                        self.cfg.provincial_lead_max,
                    )
                    arrival = departure - lead
                    # The simulation begins empty at time zero. Do not create
                    # passengers whose scheduled arrival would be before zero.
                    if arrival < 0:
                        continue
                    p = self._new_passenger(
                        "provincial", cabin, arrival, price, departure)
                    flight.passengers.append(p)
                    self.provincial_total += 1
                    self.ticket_revenue += price
                    self.schedule(arrival, 1, "passenger_arrival", p)
            departure += 360.0

        # Commuter arrivals form a Poisson process.
        rate_per_minute = self.cfg.commuter_arrival_rate_per_hour / 60.0
        if rate_per_minute > 0:
            arrival = self.rng.expovariate(rate_per_minute)
            while arrival <= horizon:
                p = self._new_passenger(
                    "commuter", "coach", arrival,
                    self.cfg.commuter_ticket, None)
                self.commuter_total += 1
                self.ticket_revenue += self.cfg.commuter_ticket
                self.schedule(arrival, 1, "passenger_arrival", p)
                arrival += self.rng.expovariate(rate_per_minute)

        commuter_flights = sum(f.flight_type == "commuter" for f in self.flights)
        provincial_flights = sum(f.flight_type == "provincial" for f in self.flights)
        self.flight_operating_cost = (
            commuter_flights * self.cfg.commuter_flight_cost
            + provincial_flights * self.cfg.provincial_flight_cost
        )

    def _pool_for_checkin(self, p: Passenger) -> ResourcePool:
        return self.business_checkin if p.cabin == "business" else self.coach_checkin

    def _pool_for_security(self, p: Passenger) -> ResourcePool:
        return self.business_security if p.cabin == "business" else self.coach_security

    def _checkin_service_time(self, p: Passenger) -> float:
        # Independent exponential components are added together.
        return (
            exponential(self.rng, self.cfg.boarding_pass_mean)
            + sum(exponential(self.rng, self.cfg.bag_processing_mean_per_bag)
                  for _ in range(p.bags))
            + exponential(self.rng, self.cfg.other_delay_mean)
        )

    def _security_service_time(self) -> float:
        return exponential(self.rng, self.cfg.security_mean)

    def _start_checkin(self, p: Passenger, pool: ResourcePool) -> None:
        pool.available_servers -= 1
        p.checkin_start = self.now
        entered = p.checkin_queue_enter
        p.checkin_wait = self.now - (entered if entered is not None else self.now)
        self.checkin_waits.append(p.checkin_wait)
        duration = self._checkin_service_time(p)
        pool.busy_time += min(duration, max(0.0, self.cfg.horizon - self.now))
        self.schedule(self.now + duration, 0, "checkin_complete", (p, pool))
        self.log(f"Passenger {p.passenger_id} starts {pool.name}.")

    def _arrive_checkin(self, p: Passenger) -> None:
        p.checkin_queue_enter = self.now
        pool = self._pool_for_checkin(p)
        if pool.available_servers > 0:
            self._start_checkin(p, pool)
        else:
            pool.enqueue(p, self.now)
            self.log(f"Passenger {p.passenger_id} joins {pool.name} queue.")

    def _checkin_complete(self, p: Passenger, pool: ResourcePool) -> None:
        p.checkin_end = self.now
        pool.available_servers += 1
        next_p = pool.dequeue(self.now)
        if next_p is not None:
            next_p.checkin_queue_enter = next_p.checkin_queue_enter
            self._start_checkin(next_p, pool)
        self._arrive_security(p)

    def _start_security(self, p: Passenger, pool: ResourcePool) -> None:
        pool.available_servers -= 1
        p.security_start = self.now
        entered = p.security_queue_enter
        p.security_wait = self.now - (entered if entered is not None else self.now)
        self.security_waits.append(p.security_wait)
        duration = self._security_service_time()
        pool.busy_time += min(duration, max(0.0, self.cfg.horizon - self.now))
        self.schedule(self.now + duration, 0, "security_complete", (p, pool))

    def _arrive_security(self, p: Passenger) -> None:
        p.security_queue_enter = self.now
        pool = self._pool_for_security(p)
        if pool.available_servers > 0:
            self._start_security(p, pool)
        else:
            pool.enqueue(p, self.now)

    def _security_complete(self, p: Passenger, pool: ResourcePool) -> None:
        p.security_end = self.now
        pool.available_servers += 1
        next_p = pool.dequeue(self.now)
        if next_p is not None:
            self._start_security(next_p, pool)

        if p.passenger_type == "commuter":
            p.outcome = "waiting_at_gate"
            self.commuter_gate.append(p)
        elif p.outcome != "missed":
            if self.now <= (p.flight_departure or 0.0) + 1e-9:
                p.outcome = "boarded"
                self.provincial_boarded += 1
            else:
                self._miss_provincial(p)

    def _miss_provincial(self, p: Passenger) -> None:
        if p.outcome in ("missed", "boarded"):
            return
        p.outcome = "missed"
        self.provincial_missed += 1
        lead_time = (p.flight_departure or 0.0) - p.arrival_time
        if lead_time >= 90.0:
            p.refund = p.ticket_price
            self.refunds += p.refund

    def _commuter_departure(self, flight: Flight) -> None:
        # FIFO: earliest passengers at the gate board first.
        while self.commuter_gate and flight.boarded < flight.capacity:
            p = self.commuter_gate.popleft()
            p.outcome = "boarded"
            p.gate_wait = self.now - (p.security_end or self.now)
            self.gate_waits.append(p.gate_wait)
            flight.passengers.append(p)
            flight.boarded += 1
            self.commuter_boarded += 1

    def _provincial_departure(self, flight: Flight) -> None:
        # Anyone not through security by departure misses this flight.
        for p in flight.passengers:
            if p.outcome not in ("boarded", "missed"):
                self._miss_provincial(p)

    def _mean(self, values: List[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def results(self) -> Dict[str, float]:
        horizon = self.cfg.horizon
        total_checkin_servers = (
            self.business_checkin.server_count + self.coach_checkin.server_count)
        total_security_servers = (
            self.business_security.server_count + self.coach_security.server_count)
        checkin_busy = self.business_checkin.busy_time + self.coach_checkin.busy_time
        security_busy = self.business_security.busy_time + self.coach_security.busy_time
        checkin_util = checkin_busy / (total_checkin_servers * horizon)
        security_util = security_busy / (total_security_servers * horizon)

        provincial_missed_pct = (
            100.0 * self.provincial_missed / self.provincial_total
            if self.provincial_total else 0.0)
        commuter_left_pct = (
            100.0 * self.commuter_left_behind_at_horizon / self.commuter_total
            if self.commuter_total else 0.0)
        net_revenue = self.ticket_revenue - self.refunds
        total_cost = self.flight_operating_cost + self.staffing_cost

        return {
            "seed": self.seed,
            "passengers_total": len(self.passengers),
            "commuter_passengers": self.commuter_total,
            "provincial_passengers": self.provincial_total,
            "mean_checkin_wait_min": self._mean(self.checkin_waits),
            "mean_security_wait_min": self._mean(self.security_waits),
            "mean_commuter_gate_wait_min": self._mean(self.gate_waits),
            "mean_checkin_queue_length": (
                self.business_checkin.queue_stats.mean_length(horizon)
                + self.coach_checkin.queue_stats.mean_length(horizon)),
            "max_checkin_queue_length": max(
                self.business_checkin.queue_stats.maximum,
                self.coach_checkin.queue_stats.maximum),
            "mean_security_queue_length": (
                self.business_security.queue_stats.mean_length(horizon)
                + self.coach_security.queue_stats.mean_length(horizon)),
            "max_security_queue_length": max(
                self.business_security.queue_stats.maximum,
                self.coach_security.queue_stats.maximum),
            "checkin_utilization_pct": 100.0 * checkin_util,
            "security_utilization_pct": 100.0 * security_util,
            "provincial_missed_pct": provincial_missed_pct,
            "provincial_boarded": self.provincial_boarded,
            "provincial_missed": self.provincial_missed,
            "commuter_boarded": self.commuter_boarded,
            "commuter_left_behind_at_horizon": self.commuter_left_behind_at_horizon,
            "commuter_left_behind_pct": commuter_left_pct,
            "ticket_revenue": self.ticket_revenue,
            "refunds": self.refunds,
            "flight_operating_cost": self.flight_operating_cost,
            "staffing_cost": self.staffing_cost,
            "staffing_cost_pct_of_ticket_revenue": (
                100.0 * self.staffing_cost / self.ticket_revenue
                if self.ticket_revenue else 0.0),
            "profit": net_revenue - total_cost,
        }

    def run(self) -> Dict[str, float]:
        while self.events:
            time, priority, _, event_type, payload = heapq.heappop(self.events)
            if time > self.cfg.horizon + 1e-9:
                break
            self.now = time

            if event_type == "passenger_arrival":
                self._arrive_checkin(payload)
            elif event_type == "checkin_complete":
                p, pool = payload
                self._checkin_complete(p, pool)
            elif event_type == "security_complete":
                p, pool = payload
                self._security_complete(p, pool)
            elif event_type == "commuter_departure":
                self._commuter_departure(payload)
            elif event_type == "provincial_departure":
                self._provincial_departure(payload)
            else:
                raise RuntimeError(f"Unknown event type: {event_type}")

        self.commuter_left_behind_at_horizon = len(self.commuter_gate)

        # Staffing cost is the scheduled number of check-in agents multiplied
        # by wage and total simulated hours.
        checkin_agents = (
            self.cfg.business_checkin_servers + self.cfg.coach_checkin_servers)
        self.staffing_cost = (
            checkin_agents * self.cfg.checkin_agent_wage_per_hour
            * self.cfg.horizon_days * 24.0
        )
        return self.results()
