"""Event-driven simulation of competing model uploads (Sec. III-B, Eqs. 8, 12, 16).

Rules (taken from the paper's equations):
  * The server's uplink has SERVER_BANDWIDTH_MHZ in total (Eq. 16). A vehicle
    uses its own bandwidth b_v; it can only start when that much is free,
    otherwise it waits in a FIFO queue. The wait is T_wt in Eq. 12.
  * While several vehicles upload at the same time (set C), each one's rate
    follows Eq. 8: bandwidth divided by |C| and the others' signals count as
    interference. Rates are recomputed whenever a job starts or ends.
  * A job fails if its deadline (vehicle leaves coverage, or the round's hard
    barrier) passes before all its bits are sent.

Usage:
    ch = UplinkChannel(cfg, t0)
    ch.add(UploadJob(...)); ...
    finished = ch.advance(t_end)     # jobs that completed or failed up to t_end
The channel can be advanced step by step (asynchronous FL adds jobs over time).
"""

from dataclasses import dataclass, field

from .channel import rate_bps

EPS = 1e-9


@dataclass
class UploadJob:
    vid: int
    ready: float          # earliest start time (training finished, scheduled slot reached)
    bits: float           # bits to send, including retransmissions (Eq. 6)
    bandwidth: float      # b_v in Hz
    power: float          # p_v in W
    gain: float           # h_v (Eq. 7)
    fading: float         # α_v (Eq. 8)
    deadline: float       # must finish before this time
    payload: object = None  # anything the caller wants back (e.g. the decision)
    # Filled in by the simulator:
    start: float = None
    end: float = None
    status: str = "pending"   # pending -> waiting -> active -> done | failed
    remaining: float = field(default=None, repr=False)

    @property
    def wait_time(self):
        return None if self.start is None else self.start - self.ready


class UplinkChannel:
    def __init__(self, cfg, t0: float):
        self.cfg = cfg
        self.now = t0
        self.capacity = cfg.SERVER_BANDWIDTH_MHZ * 1e6
        self.queue = []      # pending + waiting jobs, in order of ready time
        self.active = []

    def add(self, job: UploadJob):
        self._check_size(job)
        job.remaining = job.bits
        job.ready = max(job.ready, self.now)
        self.queue.append(job)
        self.queue.sort(key=lambda j: j.ready)

    def _rates(self):
        """Eq. 8 rate for every active job."""
        signals = [j.power * j.gain * j.fading for j in self.active]
        total = sum(signals)
        n = len(self.active)
        return [rate_bps(j.bandwidth, j.power, j.gain, j.fading, self.cfg,
                         n_sharing=n, interference_w=total - s)
                for j, s in zip(self.active, signals)]

    def _check_size(self, job: UploadJob):
        """Eq. 16: Σ b_v <= B_server, so no single upload can be given more than the whole pool.

        Without this cap a request larger than the pool (e.g. 30 MHz in a 25 MHz pool) could
        never start, and because admission is FIFO it would block every job behind it.
        """
        job.bandwidth = min(job.bandwidth, self.capacity)

    def _admit(self):
        """Start waiting jobs in FIFO order while bandwidth (Eq. 16) allows."""
        used = sum(j.bandwidth for j in self.active)
        for j in list(self.queue):
            if j.ready > self.now + EPS:
                break
            j.status = "waiting"
            if used + j.bandwidth > self.capacity + EPS:
                break                       # head-of-line job must wait
            self.queue.remove(j)
            j.status, j.start = "active", self.now
            self.active.append(j)
            used += j.bandwidth

    def _expire(self, finished):
        """Fail jobs whose deadline has passed."""
        for group in (self.active, self.queue):
            for j in list(group):
                if j.deadline <= self.now + EPS:
                    group.remove(j)
                    j.status, j.end = "failed", self.now
                    finished.append(j)

    def advance(self, t_end: float) -> list:
        """Run the channel until t_end; return jobs that finished or failed meanwhile."""
        finished = []
        while True:
            self._expire(finished)
            self._admit()
            rates = self._rates()

            # Next event: a completion, a job becoming ready, a deadline, or t_end.
            t_next = t_end
            for j, r in zip(self.active, rates):
                t_next = min(t_next, self.now + j.remaining / r, j.deadline)
            for j in self.queue:
                t_next = min(t_next, j.deadline)
                if j.ready > self.now + EPS:
                    t_next = min(t_next, j.ready)
            t_next = max(t_next, self.now)

            dt = t_next - self.now
            for j, r in zip(self.active, rates):
                j.remaining -= r * dt
            self.now = t_next

            for j in list(self.active):
                if j.remaining <= j.bits * 1e-9:
                    self.active.remove(j)
                    j.status, j.end, j.remaining = "done", self.now, 0.0
                    finished.append(j)

            if self.now >= t_end - EPS:
                self._expire(finished)
                return finished
