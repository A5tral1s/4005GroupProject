class AirportSimulation:
    """
    Event priorities at identical timestamps:
      0: service completions
      1: passenger arrivals
      2: flight departures

    """

    def __init__(self, config: Optional[Config] = None, seed: int = 1000,
                 trace: bool = False) -> None:
        self.cfg = config or Config()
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

    # Event scheduling 

    def schedule(self, time: float, priority: int, event_type: str,
                 payload: object) -> None:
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

    # Build scheduled flights and passenger arrival events

    def _create_flights_and_arrivals(self) -> None:
        horizon = self.cfg.horizon

        
        t = 30.0
        while t <= horizon:
            flight = Flight("commuter", t, self.cfg.commuter_capacity)
            self.flights.append(flight)
            self.schedule(t, 2, "commuter_departure", flight)
            self.flight_operating_cost += 0.0  # charged below after count
            t += 60.0

        
        t = 360.0
        while t <= horizon:
            flight = Flight(
                "provincial", t,
                self.cfg.provincial_coach_capacity
                + self.cfg.provincial_business_capacity
            )
            self.flights.append(flight)
            self.schedule(t, 2, "provincial_departure", flight)

            business_n = sum(
                self.rng.random() < self.cfg.provincial_business_occupancy
                for _ in range(self.cfg.provincial_business_capacity)
            )
            coach_n = sum(
                self.rng.random() < self.cfg.provincial_coach_occupancy
                for _ in range(self.cfg.provincial_coach_capacity)
            )

            for cabin, count, price in (
                ("business", business_n, self.cfg.provincial_business_ticket),
                ("coach", coach_n, self.cfg.provincial_coach_ticket),
            ):
                for _ in range(count):
                    lead = generate_truncated_normal(
                        self.rng,
                        self.cfg.provincial_lead_mean,
                        self.cfg.provincial_lead_variance,
                        self.cfg.provincial_lead_min,
                        self.cfg.provincial_lead_max,
                    )
                    arrival = t - lead

                    p = self._new_passenger(
                        "provincial", cabin, arrival, price, t)
                    flight.passengers.append(p)
                    self.provincial_total += 1
                    self.ticket_revenue += price
                    self.schedule(arrival, 1, "passenger_arrival", p)
            t += 360.0

        commuter_count = 0
        
        rate_per_minute = self.cfg.commuter_arrival_rate_per_hour / 60.0
        if rate_per_minute > 0:
            t = self.rng.expovariate(rate_per_minute)
            while t <= horizon:
                p = self._new_passenger(
                    "commuter", "coach", t, self.cfg.commuter_ticket, None)
                self.commuter_total += 1
                self.ticket_revenue += self.cfg.commuter_ticket
                self.schedule(t, 1, "passenger_arrival", p)
                commuter_count += 1
                t += self.rng.expovariate(rate_per_minute)

        commuter_flights = sum(f.flight_type == "commuter" for f in self.flights)
        provincial_flights = sum(f.flight_type == "provincial" for f in self.flights)
        self.flight_operating_cost = (
            commuter_flights * self.cfg.commuter_flight_cost
            + provincial_flights * self.cfg.provincial_flight_cost
        )

    def _new_passenger(self, passenger_type: str, cabin: str,
                       arrival: float, price: float,
                       flight_departure: Optional[float]) -> Passenger:
        p = Passenger(
            self.next_passenger_id, passenger_type, cabin,
            arrival, price, flight_departure
        )
        self.next_passenger_id += 1
        p.bags = generate_bags(self.rng, passenger_type)
        self.passengers.append(p)
        return p

    # Service-time generation 

    def _checkin_service_time(self, p: Passenger) -> float:
       
        total = exponential(self.rng, self.cfg.boarding_pass_mean)
        for _ in range(p.bags):
            total += exponential(self.rng, self.cfg.bag_processing_mean_per_bag)
        total += exponential(self.rng, self.cfg.other_delay_mean)
        return total

    def _security_service_time(self) -> float:
        return exponential(self.rng, self.cfg.security_mean)

    # Check-in and security resource operations

    def _pool_for_checkin(self, p: Passenger) -> ResourcePool:
        return self.business_checkin if p.cabin == "business" else self.coach_checkin

    def _pool_for_security(self, p: Passenger) -> ResourcePool:
        return self.business_security if p.cabin == "business" else self.coach_security

    def _start_checkin(self, p: Passenger, pool: ResourcePool) -> None:
        pool.available_servers -= 1
        p.checkin_start = self.now
        p.checkin_wait = self.now - (p.checkin_queue_enter or self.now)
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
        self.log(f"Passenger {p.passenger_id} completes check-in.")
        next_p = pool.dequeue(self.now)
        if next_p is not None:
            self._start_checkin(next_p, pool)
        self._arrive_security(p)

    def _arrive_security(self, p: Passenger) -> None:
        p.security_queue_enter = self.now
        pool = self._pool_for_security(p)
        if pool.available_servers > 0:
            self._start_security(p, pool)
        else:
            pool.enqueue(p, self.now)
            self.log(f"Passenger {p.passenger_id} joins {pool.name} queue.")

    def _start_security(self, p: Passenger, pool: ResourcePool) -> None:
        pool.available_servers -= 1
        p.security_start = self.now
        p.security_wait = self.now - (p.security_queue_enter or self.now)
        self.security_waits.append(p.security_wait)
        duration = self._security_service_time()
        pool.busy_time += min(duration, max(0.0, self.cfg.horizon - self.now))
        self.schedule(self.now + duration, 0, "security_complete", (p, pool))
        self.log(f"Passenger {p.passenger_id} starts {pool.name}.")

    def _security_complete(self, p: Passenger, pool: ResourcePool) -> None:
        p.security_end = self.now
        pool.available_servers += 1
        self.log(f"Passenger {p.passenger_id} completes security.")
        next_p = pool.dequeue(self.now)
        if next_p is not None:
            self._start_security(next_p, pool)

        if p.passenger_type == "commuter":
            p.outcome = "waiting_at_gate"
            p.gate_wait = 0.0
            self.commuter_gate.append(p)
        else:
        
            if self.now <= p.flight_departure + 1e-9:
                p.outcome = "boarded"
                self.provincial_boarded += 1
            else:
                self._miss_provincial(p)

    def _miss_provincial(self, p: Passenger) -> None:
        if p.outcome == "missed" or p.outcome == "boarded":
            return
        p.outcome = "missed"
        self.provincial_missed += 1
        lead_time = p.flight_departure - p.arrival_time
        if lead_time >= 90.0:
            p.refund = p.ticket_price
            self.refunds += p.refund

    # Flight departures

    def _commuter_departure(self, flight: Flight) -> None:
        # FIFO: passengers who reached the gate earliest board first.
        while self.commuter_gate and flight.boarded < flight.capacity:
            p = self.commuter_gate.popleft()
            p.outcome = "boarded"
            p.gate_wait = self.now - p.security_end
            self.gate_waits.append(p.gate_wait)
            flight.passengers.append(p)
            flight.boarded += 1
            self.commuter_boarded += 1
        self.log(f"Commuter flight departs; boarded {flight.boarded}.")

    def _provincial_departure(self, flight: Flight) -> None:
        
        self.log(f"Provincial flight departs at {self.now:.2f}.")

    #  Main event loop 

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
                raise RuntimeError(f"Unknown event: {event_type}")

        
        for p in self.passengers:
            if (p.passenger_type == "provincial"
                    and p.outcome == "in_system"
                    and p.flight_departure is not None
                    and p.flight_departure <= self.cfg.horizon):
                
                if p.security_end is None:
                    self._miss_provincial(p)

        self.commuter_left_behind_at_horizon = len(self.commuter_gate)

       
        total_checkin_agents = (
            self.cfg.business_checkin_servers + self.cfg.coach_checkin_servers
        )
        self.staffing_cost = (
            total_checkin_agents * self.cfg.checkin_agent_wage_per_hour
            * self.cfg.horizon_days * 24.0
        )

        return self.results()
