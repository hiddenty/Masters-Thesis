"""The chain prober (src/prober.py), offline: its packets, its reading of
replies, and its schedule, on a simulated network and clock. The sandbox
this was written in has no IPv6, so the raw socket is exercised on the
VM."""
import errno
import struct

import pytest

import prober as PB

ID = 0x4242


def request(ident, seq):
    return PB.echo(ident, seq, 0)


def ipv6(next_header: int) -> bytes:
    return bytes([0x60, 0, 0, 0, 0, 16, next_header, 3]) + bytes(32)


def error(typ, code, ident, seq, next_header=PB.NEXT_HEADER_ICMP6):
    return struct.pack("!BBHI", typ, code, 0, 0) + ipv6(next_header) + request(ident, seq)


def test_an_echo_request_carries_identifier_sequence_and_send_time():
    pkt = PB.echo(ID, 70000, 123456789)
    assert struct.unpack("!BBHHHQ", pkt) == (128, 0, 0, ID, 70000 & 0xFFFF, 123456789)


@pytest.mark.parametrize("data, want", [
    (struct.pack("!BBHHH", 129, 0, 0, ID, 7), (7, "R")),
    (struct.pack("!BBHHH", 129, 0, 0, ID + 1, 7), None),            # another run's reply
    (error(3, 0, ID, 9), (9, "TE")),
    (error(1, 0, ID, 11), (11, "U0")),
    (error(1, 3, ID, 12), (12, "U3")),
    (error(3, 0, ID + 1, 9), None),
    (error(3, 0, ID, 9, next_header=43), None),     # inside an SRv6 tunnel: not ours to read
    (struct.pack("!BBH", 135, 0, 0) + bytes(20), None),              # neighbour solicitation
    (b"\x81\x00", None),
])
def test_replies_are_read_by_identifier(data, want):
    assert PB.classify(data, ID) == want


class Net:
    """A clock, a socket and a network: replies arrive after a delay chosen
    per probe; probe numbers in `fail` raise a send error."""

    def __init__(self, reply, fail=()):
        self.now, self.queue, self.sends = 0, [], []
        self.reply, self.fail = reply, set(fail)

    def clock(self):
        return self.now

    def stamp(self):
        return 1_000_000_000_000 + self.now

    def wait(self, r, w, x, timeout):
        target = self.now + int(round(timeout * 1e9))
        due = [t for t, _, _ in self.queue]
        if due and min(due) <= target:
            self.now = max(self.now, min(due))
            return [self], [], []
        self.now = target
        return [], [], []

    def recvfrom(self, n):
        ready = [q for q in self.queue if q[0] <= self.now]
        if not ready:
            raise BlockingIOError
        self.queue.remove(ready[0])
        return ready[0][1], (ready[0][2], 0, 0, 0)

    def sendto(self, pkt, addr):
        seq = struct.unpack("!H", pkt[6:8])[0]
        self.sends.append((self.now, seq))
        if seq in self.fail:
            raise OSError(errno.ENETUNREACH, "Network is unreachable")
        r = self.reply(seq)
        if r:
            delay, data, who = r
            self.queue.append((self.now + delay, data, who))


def test_a_run_keeps_its_schedule_and_records_every_outcome():
    """Probe 0 is answered late, after probe 1 has gone out; probe 2
    expires at DNVR; probe 3 cannot be sent; probe 4 is never answered."""
    def reply(k):
        return {0: (7_000_000, struct.pack("!BBHHH", 129, 0, 0, ID, 0), "fc00:aaaa::6"),
                1: (300_000, struct.pack("!BBHHH", 129, 0, 0, ID, 1), "fc00:aaaa::6"),
                2: (400_000, error(3, 0, ID, 2), "fc00:aaaa::3")}.get(k)
    net = Net(reply, fail={3})
    sent, errors, fate = PB.run(net, "fc00:aaaa::6", 5, 5_000_000, ID,
                                clock=net.clock, stamp=net.stamp, wait=net.wait,
                                after_ns=300_000_000)
    assert [t for t, _ in net.sends] == [0, 5_000_000, 10_000_000, 15_000_000, 20_000_000]
    assert {k: t - 1_000_000_000_000 for k, t in sent.items()} == {
        0: 0, 1: 5_000_000, 2: 10_000_000, 3: 15_000_000, 4: 20_000_000}
    assert errors == {3: errno.ENETUNREACH}
    assert {k: (o, who, t - 1_000_000_000_000) for k, (o, who, t) in fate.items()} == {
        0: ("R", "fc00:aaaa::6", 7_000_000), 1: ("R", "fc00:aaaa::6", 5_300_000),
        2: ("TE", "fc00:aaaa::3", 10_400_000)}
    out = PB.lines(sent, errors, fate)
    assert out[2] == f"2 {1_000_010_000_000} TE fc00:aaaa::3 {1_000_010_400_000}"
    assert out[3] == f"3 {1_000_015_000_000} E{errno.ENETUNREACH} - -"
    assert out[4] == f"4 {1_000_020_000_000} - - -"


def test_the_prober_needs_only_the_standard_library():
    """It runs under the container's python3, where the project's modules
    are not installed."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(PB))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
             for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree)
              if isinstance(n, ast.ImportFrom) and n.module}
    assert names <= {"ctypes", "os", "select", "socket", "struct", "sys", "time"}
