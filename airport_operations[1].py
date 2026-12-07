"""Main SFMA airport simulation. Uses the partner's original helper modules unchanged."""
from dataclasses import dataclass, field
from collections import deque
import heapq
import random
import math

import arrivalTimes  # Partner's original file; not modified.

@dataclass
class Config:
    horizon_days: float = 7.0
    commuter_arrival_rate_per_hour: float = 40.0
    commuter_capacity: int = 40
    provincial_coach_capacity: int = 140
    provincial_business_capacity: int = 40
    provincial_coach_occupancy: float = 0.85
    provincial_business_occupancy: float = 0.75
    provincial_lead_mean: float = 75.0
    provincial_lead_variance: float = 50.0
    provincial_lead_min: float = 0.0
    provincial_lead_max: float = 120.0
    business_checkin_servers: int = 1
    coach_checkin_servers: int = 3
    business_security_servers: int = 1
    coach_security_servers: int = 2
    boarding_pass_mean: float = 2.0
    bag_processing_mean_per_bag: float = 1.0
    other_delay_mean: float = 3.0
    security_mean: float = 3.0
    provincial_business_ticket: float = 1000.0
    provincial_coach_ticket: float = 500.0
    commuter_ticket: float = 200.0
    provincial_flight_cost: float = 12000.0
    commuter_flight_cost: float = 1500.0
    checkin_agent_wage_per_hour: float = 35.0

    @property
    def horizon(self):
        return self.horizon_days * 24 * 60

@dataclass
class Passenger:
    passenger_id: int
    passenger_type: str
    cabin: str
    arrival_time: float
    ticket_price: float
    flight_departure: float = None
    bags: int = 0
    checkin_queue_enter: float = None
    security_queue_enter: float = None
    checkin_end: float = None
    security_end: float = None
    outcome: str = "in_system"
    gate_wait: float = 0.0
    refund: float = 0.0
    left_behind_counted: bool = False

@dataclass
class Flight:
    flight_type: str
    departure_time: float
    capacity: int
    passengers: list = field(default_factory=list)
    boarded: int = 0

class QueueStats:
    def __init__(self):
        self.area = 0.0
        self.last_time = 0.0
        self.length = 0
        self.maximum = 0

    def change(self, now, new_length):
        self.area += self.length * (now - self.last_time)
        self.last_time = now
        self.length = new_length
        self.maximum = max(self.maximum, new_length)

    def mean_length(self, horizon):
        area = self.area + self.length * (horizon - self.last_time)
        return area / horizon if horizon else 0.0

class ResourcePool:
    def __init__(self, name, servers):
        if servers < 1:
            raise ValueError(f"{name} must have at least one server")
        self.name = name
        self.server_count = servers
        self.available_servers = servers
        self.queue = deque()
        self.queue_stats = QueueStats()
        self.busy_time = 0.0

    def enqueue(self, passenger, now):
        self.queue.append(passenger)
        self.queue_stats.change(now, len(self.queue))

    def dequeue(self, now):
        if not self.queue:
            return None
        passenger = self.queue.popleft()
        self.queue_stats.change(now, len(self.queue))
        return passenger

class AirportSimulation:
    def __init__(self, config=None, seed=1000, trace=False):
        self.cfg = config or Config()
        self.seed = seed
        self.rng = random.Random(seed)
        self.trace = trace
        self.now = 0.0
        self.events = []
        self.event_counter = 0
        self.next_id = 1
        self.passengers = []
        self.flights = []
        self.commuter_gate = deque()
        self.checkin_waits = []
        self.security_waits = []
        self.gate_waits = []
        self.provincial_total = self.provincial_boarded = self.provincial_missed = 0
        self.commuter_total = self.commuter_boarded = 0
        self.commuter_left_behind = 0
        self.commuter_waiting_at_horizon = 0
        self.ticket_revenue = self.refunds = 0.0
        self.flight_operating_cost = self.staffing_cost = 0.0
        self.business_checkin = ResourcePool("business check-in", self.cfg.business_checkin_servers)
        self.coach_checkin = ResourcePool("coach check-in", self.cfg.coach_checkin_servers)
        self.business_security = ResourcePool("business security", self.cfg.business_security_servers)
        self.coach_security = ResourcePool("coach security", self.cfg.coach_security_servers)
        self._create_system()

    def log(self, message):
        if self.trace:
            print(f"[{self.now:.2f}] {message}")

    def schedule(self, time, priority, kind, payload):
        if time <= self.cfg.horizon + 1e-9:
            self.event_counter += 1
            heapq.heappush(self.events, (time, priority, self.event_counter, kind, payload))

    def _bags(self, passenger_type):
        # Baggage probabilities are taken from the project specification and
        # the partner's PassengerSeats.py constants; this avoids importing
        # that file because it executes a demonstration loop at import time.
        x = self.rng.random()
        if passenger_type == "commuter":
            return 0 if x < 0.70 else (1 if x < 0.95 else 2)
        return 0 if x < 0.30 else (1 if x < 0.80 else 2)

    def _new_passenger(self, ptype, cabin, arrival, price, departure=None):
        p = Passenger(self.next_id, ptype, cabin, arrival, price, departure)
        self.next_id += 1
        p.bags = self._bags(ptype)
        self.passengers.append(p)
        return p

    def _provincial_leads(self, count, seed):
        # Reuse the partner's original normal-variate generator, then reject
        # samples outside the specified physical limits to obtain truncation.
        leads = []
        attempt = 0
        while len(leads) < count:
            sample = arrivalTimes.generate_provincial_times(1, 0, seed + attempt)[0][0]
            if self.cfg.provincial_lead_min <= sample <= self.cfg.provincial_lead_max:
                leads.append(float(sample))
            attempt += 1
        return leads

    def _create_system(self):
        H = self.cfg.horizon
        # Commuter departures at :30 every hour.
        t = 30.0
        while t <= H:
            f = Flight("commuter", t, self.cfg.commuter_capacity)
            self.flights.append(f)
            self.schedule(t, 2, "commuter_departure", f)
            t += 60.0

        # Empty start at 00:00 means passengers for the midnight departure
        # would need pre-horizon arrivals. First modeled provincial flight: 06:00.
        t = 360.0
        flight_index = 0
        while t <= H:
            f = Flight("provincial", t,
                       self.cfg.provincial_coach_capacity + self.cfg.provincial_business_capacity)
            self.flights.append(f)
            self.schedule(t, 2, "provincial_departure", f)

            # Partner's original helper generates the seat-status arrays.
            if (self.cfg.provincial_business_occupancy == 0.75
                    and self.cfg.provincial_coach_occupancy == 0.85):
                business_status, coach_status = arrivalTimes.generate_provincial_seats(
                    self.seed + 7000 + flight_index
                )
                nb = sum(x == "Filled" for x in business_status)
                nc = sum(x == "Filled" for x in coach_status)
            else:
                # For non-default scenario settings, use the requested
                # probabilities directly without changing the partner module.
                seat_rng = random.Random(self.seed + 7000 + flight_index)
                nb = sum(seat_rng.random() < self.cfg.provincial_business_occupancy
                         for _ in range(self.cfg.provincial_business_capacity))
                nc = sum(seat_rng.random() < self.cfg.provincial_coach_occupancy
                         for _ in range(self.cfg.provincial_coach_capacity))
            business_leads = self._provincial_leads(nb, self.seed + 10000 + flight_index * 1000)
            coach_leads = self._provincial_leads(nc, self.seed + 20000 + flight_index * 1000)

            for cabin, leads, price in (
                ("business", business_leads, self.cfg.provincial_business_ticket),
                ("coach", coach_leads, self.cfg.provincial_coach_ticket),
            ):
                for lead in leads:
                    p = self._new_passenger("provincial", cabin, t - lead, price, t)
                    f.passengers.append(p)
                    self.provincial_total += 1
                    self.ticket_revenue += price
                    self.schedule(p.arrival_time, 1, "arrival", p)
            t += 360.0
            flight_index += 1

        # The partner's commuter generator only prints one-hour arrivals and
        # returns no list. Generate the required 7-day Poisson stream here.
        rate = self.cfg.commuter_arrival_rate_per_hour / 60.0
        if rate > 0:
            arrival = self.rng.expovariate(rate)
            while arrival <= H:
                p = self._new_passenger("commuter", "coach", arrival, self.cfg.commuter_ticket)
                self.commuter_total += 1
                self.ticket_revenue += self.cfg.commuter_ticket
                self.schedule(arrival, 1, "arrival", p)
                arrival += self.rng.expovariate(rate)

        commuter_flights = sum(f.flight_type == "commuter" for f in self.flights)
        provincial_flights = sum(f.flight_type == "provincial" for f in self.flights)
        self.flight_operating_cost = (
            commuter_flights * self.cfg.commuter_flight_cost
            + provincial_flights * self.cfg.provincial_flight_cost
        )

    def _checkin_pool(self, p):
        return self.business_checkin if p.cabin == "business" else self.coach_checkin

    def _security_pool(self, p):
        return self.business_security if p.cabin == "business" else self.coach_security

    def _checkin_service(self, p):
        total = self.rng.expovariate(1 / self.cfg.boarding_pass_mean)
        for _ in range(p.bags):
            total += self.rng.expovariate(1 / self.cfg.bag_processing_mean_per_bag)
        total += self.rng.expovariate(1 / self.cfg.other_delay_mean)
        return total

    def _start_checkin(self, p, pool):
        pool.available_servers -= 1
        self.checkin_waits.append(self.now - p.checkin_queue_enter)
        duration = self._checkin_service(p)
        pool.busy_time += max(0.0, min(self.now + duration, self.cfg.horizon) - self.now)
        self.schedule(self.now + duration, 0, "checkin_done", (p, pool))

    def _arrive_checkin(self, p):
        p.checkin_queue_enter = self.now
        pool = self._checkin_pool(p)
        if pool.available_servers:
            self._start_checkin(p, pool)
        else:
            pool.enqueue(p, self.now)

    def _checkin_done(self, p, pool):
        p.checkin_end = self.now
        pool.available_servers += 1
        next_p = pool.dequeue(self.now)
        if next_p is not None:
            self._start_checkin(next_p, pool)
        self._arrive_security(p)

    def _start_security(self, p, pool):
        pool.available_servers -= 1
        self.security_waits.append(self.now - p.security_queue_enter)
        duration = self.rng.expovariate(1 / self.cfg.security_mean)
        pool.busy_time += max(0.0, min(self.now + duration, self.cfg.horizon) - self.now)
        self.schedule(self.now + duration, 0, "security_done", (p, pool))

    def _arrive_security(self, p):
        p.security_queue_enter = self.now
        pool = self._security_pool(p)
        if pool.available_servers:
            self._start_security(p, pool)
        else:
            pool.enqueue(p, self.now)

    def _miss_provincial(self, p):
        if p.outcome in ("missed", "boarded"):
            return
        p.outcome = "missed"
        self.provincial_missed += 1
        if p.flight_departure - p.arrival_time >= 90.0:
            p.refund = p.ticket_price
            self.refunds += p.refund

    def _security_done(self, p, pool):
        p.security_end = self.now
        pool.available_servers += 1
        next_p = pool.dequeue(self.now)
        if next_p is not None:
            self._start_security(next_p, pool)
        if p.passenger_type == "commuter":
            p.outcome = "waiting_at_gate"
            self.commuter_gate.append(p)
        elif self.now <= p.flight_departure + 1e-9:
            p.outcome = "boarded"
            self.provincial_boarded += 1
        else:
            self._miss_provincial(p)

    def _commuter_departure(self, flight):
        boarded_now = 0
        while self.commuter_gate and flight.boarded < flight.capacity:
            p = self.commuter_gate.popleft()
            p.outcome = "boarded"
            p.gate_wait = self.now - p.security_end
            self.gate_waits.append(p.gate_wait)
            flight.boarded += 1
            self.commuter_boarded += 1
            boarded_now += 1
        if flight.boarded >= flight.capacity:
            for p in self.commuter_gate:
                if not p.left_behind_counted:
                    p.left_behind_counted = True
                    self.commuter_left_behind += 1
        self.log(f"Commuter flight departed; boarded {boarded_now}")

    def _provincial_departure(self, flight):
        for p in flight.passengers:
            if p.outcome == "in_system":
                self._miss_provincial(p)

    def run(self):
        while self.events:
            time, priority, _, kind, payload = heapq.heappop(self.events)
            if time > self.cfg.horizon + 1e-9:
                break
            self.now = time
            if kind == "arrival":
                self._arrive_checkin(payload)
            elif kind == "checkin_done":
                self._checkin_done(*payload)
            elif kind == "security_done":
                self._security_done(*payload)
            elif kind == "commuter_departure":
                self._commuter_departure(payload)
            elif kind == "provincial_departure":
                self._provincial_departure(payload)
        self.commuter_waiting_at_horizon = len(self.commuter_gate)
        n_checkin = self.cfg.business_checkin_servers + self.cfg.coach_checkin_servers
        self.staffing_cost = n_checkin * self.cfg.checkin_agent_wage_per_hour * self.cfg.horizon_days * 24
        return self.results()

    @staticmethod
    def _mean(values):
        return sum(values) / len(values) if values else 0.0

    def results(self):
        H = self.cfg.horizon
        ci_n = self.business_checkin.server_count + self.coach_checkin.server_count
        sec_n = self.business_security.server_count + self.coach_security.server_count
        ci_busy = self.business_checkin.busy_time + self.coach_checkin.busy_time
        sec_busy = self.business_security.busy_time + self.coach_security.busy_time
        staffing_pct = 100 * self.staffing_cost / self.ticket_revenue if self.ticket_revenue else 0.0
        profit = self.ticket_revenue - self.refunds - self.flight_operating_cost - self.staffing_cost
        return {
            "seed": self.seed,
            "passengers_total": len(self.passengers),
            "commuter_passengers": self.commuter_total,
            "provincial_passengers": self.provincial_total,
            "mean_checkin_wait_min": self._mean(self.checkin_waits),
            "mean_security_wait_min": self._mean(self.security_waits),
            "mean_commuter_gate_wait_min": self._mean(self.gate_waits),
            "mean_checkin_queue_length": self.business_checkin.queue_stats.mean_length(H) + self.coach_checkin.queue_stats.mean_length(H),
            "max_checkin_queue_length": max(self.business_checkin.queue_stats.maximum, self.coach_checkin.queue_stats.maximum),
            "mean_security_queue_length": self.business_security.queue_stats.mean_length(H) + self.coach_security.queue_stats.mean_length(H),
            "max_security_queue_length": max(self.business_security.queue_stats.maximum, self.coach_security.queue_stats.maximum),
            "checkin_utilization_pct": 100 * ci_busy / (ci_n * H),
            "security_utilization_pct": 100 * sec_busy / (sec_n * H),
            "provincial_missed_pct": 100 * self.provincial_missed / self.provincial_total if self.provincial_total else 0.0,
            "provincial_boarded": self.provincial_boarded,
            "provincial_missed": self.provincial_missed,
            "commuter_boarded": self.commuter_boarded,
            "commuter_left_behind": self.commuter_left_behind,
            "commuter_waiting_at_horizon": self.commuter_waiting_at_horizon,
            "ticket_revenue": self.ticket_revenue,
            "refunds": self.refunds,
            "flight_operating_cost": self.flight_operating_cost,
            "staffing_cost": self.staffing_cost,
            "staffing_cost_pct_revenue": staffing_pct,
            "staffing_within_5pct": staffing_pct <= 5.0,
            "profit": profit,
        }
